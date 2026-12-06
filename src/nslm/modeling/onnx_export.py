from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_ns import CausalDWConv, NSForCausalLM, NSNGramMemory, apply_partial_rope, grouped_attention

KV_MODES = ("concat", "shared")
EXPORT_META = "ns_export.json"
DECODE_ONNX = "decode.onnx"
DECODE_MAX_LEN = 2048
DECODE_TRACE_LEN = 64
KV_DIM = "kv_buffer"


@dataclass
class StateSpec:
    name: str
    shape: Tuple[int, ...]
    dtype: torch.dtype
    window: int = 0

    @property
    def is_kv(self) -> bool:
        return self.name.startswith("past_")

    @property
    def grows(self) -> bool:
        return any(d < 0 for d in self.shape)


def kv_windows(config, windowed: bool = True) -> Dict[int, int]:
    if not windowed:
        return {}
    out = {i: config.layer_window(i) for i in range(config.num_hidden_layers) if config.layer_window(i)}
    if any(w < 2 for w in out.values()):
        raise ValueError(f"attn_window={config.attn_window}：局部層的 KV 狀態要留 W−1 個位置，W 至少要 2")
    return out


def state_specs(model: NSForCausalLM, kv: str = "concat", windowed: bool = True) -> List[StateSpec]:
    c = model.config
    L = -1 if kv == "concat" else -2
    win = kv_windows(c, windowed)
    specs: List[StateSpec] = []
    for i in range(c.num_hidden_layers):
        W = win.get(i, 0)
        n = W - 1 if W else L
        specs.append(StateSpec(f"past_key.{i}", (1, c.num_key_value_heads, n, c.head_dim), torch.float32, W))
        specs.append(StateSpec(f"past_value.{i}", (1, c.num_key_value_heads, n, c.head_dim), torch.float32, W))
    for i, layer in enumerate(model.model.layers):
        if layer.engram is not None:
            n = layer.engram.max_n
            specs.append(StateSpec(f"eg_prev.{i}", (1, n - 1), torch.long))
            if layer.engram.conv is not None:
                specs.append(StateSpec(f"eg_conv.{i}", (1, layer.engram.conv.state_len, c.hidden_size), torch.float32))
        if layer.canon_a is not None:
            specs.append(StateSpec(f"canon_a.{i}", (1, layer.canon_a.state_len, c.hidden_size), torch.float32))
        if layer.canon_c is not None:
            specs.append(StateSpec(f"canon_c.{i}", (1, layer.canon_c.state_len, c.hidden_size), torch.float32))
    return specs


def initial_states(model: NSForCausalLM, kv: str = "concat", max_len: int = 2048,
                   windowed: bool = True) -> Dict[str, torch.Tensor]:
    out = {}
    for s in state_specs(model, kv, windowed):
        shape = tuple(0 if d == -1 else max_len if d == -2 else d for d in s.shape)
        if s.dtype == torch.long:
            out[s.name] = torch.full(shape, int(model.config.pad_token_id or 0), dtype=torch.long)
        else:
            out[s.name] = torch.zeros(shape, dtype=s.dtype)
    return out


class _GroupQueryAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, past_k, past_v, seqlens_k, total, num_heads: int, kv_heads: int, scale: float,
                cos=None, sin=None):
        B, T, _ = q.shape
        hd = past_k.shape[-1]
        n = int(total.reshape(-1)[0])
        P = n - T
        qq, kk = q.view(B, T, num_heads, hd), k.view(B, T, kv_heads, hd)
        if cos is not None:
            c, s = cos[P:n], sin[P:n]
            c, s = torch.cat([c, c], -1)[None, :, None], torch.cat([s, s], -1)[None, :, None]
            qq, kk = apply_partial_rope(qq, c, s), apply_partial_rope(kk, c, s)
        pk, pv = past_k.clone(), past_v.clone()
        pk[:, :, P:n] = kk.transpose(1, 2)
        pv[:, :, P:n] = v.view(B, T, kv_heads, hd).transpose(1, 2)
        mask = torch.arange(n, device=q.device)[None, :] <= (torch.arange(T, device=q.device) + P)[:, None]
        out = grouped_attention(qq.transpose(1, 2), pk[:, :, :n], pv[:, :, :n], mask, False, scale)
        return out.transpose(1, 2).reshape(B, T, num_heads * hd), pk, pv

    @staticmethod
    def symbolic(g, q, k, v, past_k, past_v, seqlens_k, total, num_heads, kv_heads, scale, cos=None, sin=None):
        rope = {} if cos is None else {"do_rotary_i": 1, "rotary_interleaved_i": 0}
        extra = [] if cos is None else [cos, sin]
        out, pk, pv = g.op("com.microsoft::GroupQueryAttention", q, k, v, past_k, past_v, seqlens_k, total, *extra,
                           num_heads_i=num_heads, kv_num_heads_i=kv_heads, scale_f=scale, outputs=3, **rope)
        out.setType(q.type())
        pk.setType(past_k.type())
        pv.setType(past_v.type())
        return out, pk, pv


def _local_mask(W: int, T, P, device) -> torch.Tensor:
    t = torch.arange(T, device=device)[:, None]
    j = torch.arange(W - 1 + T, device=device)[None, :]
    return ((j >= t) & (j < t + W) & (j + P >= W - 1))[None, None]


def _local_attention(i: int, W: int, st: Dict[str, torch.Tensor], presents: Dict[str, torch.Tensor],
                     mask: torch.Tensor, scale: float):
    def impl(q, k, v):
        kk = torch.cat([st[f"past_key.{i}"], k], dim=2)
        vv = torch.cat([st[f"past_value.{i}"], v], dim=2)
        presents[f"past_key.{i}"], presents[f"past_value.{i}"] = kk[:, :, -(W - 1):], vv[:, :, -(W - 1):]
        return grouped_attention(q, kk, vv, mask, False, scale)
    return impl


class NSOnnxStep(nn.Module):
    def __init__(self, model: NSForCausalLM, kv: str = "concat", window_kv: bool = True):
        super().__init__()
        if kv not in KV_MODES:
            raise ValueError(f"kv 只能是 {KV_MODES}：{kv}")
        if kv == "shared" and not window_kv:
            raise ValueError("kv='shared' 的局部層一定要只留視窗（GroupQueryAttention 不會套視窗）")
        self.model = model.eval()
        self.kv = kv
        for layer in self.model.model.layers:
            layer.self_attn.manual = True
        self.local = kv_windows(model.config, window_kv)
        self.specs = state_specs(model, kv, window_kv)
        self.L = model.config.num_hidden_layers
        self.needs_total_len = kv == "shared" or bool(self.local)

    def forward(self, input_ids: torch.Tensor, *args: torch.Tensor):
        if self.needs_total_len:
            total_len, states = args[0], args[1:]
        else:
            total_len, states = None, args
        st = {s.name: t for s, t in zip(self.specs, states)}
        T = input_ids.shape[1]
        presents: Dict[str, torch.Tensor] = {}
        small = {k: v for k, v in st.items() if not k.startswith("past_")}
        layers = self.model.model.layers
        c = self.model.config
        scale = 1.0 / float(c.head_dim) ** 0.5
        impls = {}
        if total_len is not None:
            P = total_len.reshape(1) - T
            position_ids = (torch.arange(T, device=input_ids.device) + P).unsqueeze(0)
            masks = {W: _local_mask(W, T, P, input_ids.device) for W in set(self.local.values())}
            for i, W in self.local.items():
                impls[i] = _local_attention(i, W, st, presents, masks[W], scale)
        if self.kv == "shared":
            total32 = total_len.to(torch.int32)
            seqlens_k, total_scalar = total32 - 1, total32.reshape(())

            def make_impl(i):
                def impl(q, k, v):
                    B = q.shape[0]
                    flat = lambda t: t.transpose(1, 2).reshape(B, T, t.shape[1] * c.head_dim)
                    out, pk, pv = _GroupQueryAttention.apply(flat(q), flat(k), flat(v), st[f"past_key.{i}"],
                                                             st[f"past_value.{i}"], seqlens_k, total_scalar,
                                                             c.num_attention_heads, c.num_key_value_heads, scale)
                    presents[f"past_key.{i}"], presents[f"past_value.{i}"] = pk, pv
                    return out.view(B, T, c.num_attention_heads, c.head_dim).transpose(1, 2)
                return impl

            for i in range(self.L):
                if i not in self.local:
                    impls[i] = make_impl(i)
            updates, mask = [None] * self.L, None
        else:
            glob = [i for i in range(self.L) if i not in self.local]
            mask = None
            if glob:
                Pg = st[f"past_key.{glob[0]}"].shape[2]
                q_pos = torch.arange(T, device=input_ids.device) + Pg
                if total_len is None:
                    position_ids = q_pos.unsqueeze(0)
                k_pos = torch.arange(Pg + T, device=input_ids.device)
                mask = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)).unsqueeze(0).unsqueeze(0)

            def make_update(i):
                def upd(k, v):
                    kk = torch.cat([st[f"past_key.{i}"], k], dim=2)
                    vv = torch.cat([st[f"past_value.{i}"], v], dim=2)
                    presents[f"past_key.{i}"], presents[f"past_value.{i}"] = kk, vv
                    return kk, vv
                return upd

            updates = [make_update(i) for i in range(self.L)]
        try:
            for i, impl in impls.items():
                layers[i].self_attn.attn_impl = impl
            hidden = self.model.model.run(input_ids, position_ids, updates, mask, False, small, None)
        finally:
            for i in impls:
                layers[i].self_attn.attn_impl = None
        logits = self.model.lm_head(hidden[:, -1:, :])[:, 0]
        presents.update({k: v for k, v in small.items()})
        return (logits, *[presents[s.name] for s in self.specs])


class _RotaryEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, position_ids, cos, sin, num_heads: int, rot: int):
        c, s = cos[position_ids], sin[position_ids]
        c, s = torch.cat([c, c], -1)[:, None], torch.cat([s, s], -1)[:, None]
        return apply_partial_rope(x, c, s)

    @staticmethod
    def symbolic(g, x, position_ids, cos, sin, num_heads, rot):
        hd = x.type().sizes()[-1] if x.type().sizes() else None
        attrs = {"interleaved_i": 0}
        if hd is None or rot < hd:
            attrs.update(rotary_embedding_dim_i=rot, num_heads_i=num_heads)
        out = g.op("com.microsoft::RotaryEmbedding", x, position_ids, cos, sin, **attrs)
        out.setType(x.type())
        return out


def gqa_rotary_ok(config) -> bool:
    half = config.rotary_dim // 2
    return half > 0 and half % 8 == 0 and 2 * half <= config.head_dim


class _NoRotary(nn.Module):
    def forward(self, position_ids, dtype):
        return None, None


class _RotaryTable(nn.Module):
    def __init__(self, inv_freq: torch.Tensor, max_len: int):
        super().__init__()
        freqs = torch.arange(max_len, dtype=torch.float32)[:, None] * inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos())
        self.register_buffer("sin", emb.sin())

    def forward(self, position_ids, dtype):
        return self.cos[position_ids].unsqueeze(1).to(dtype), self.sin[position_ids].unsqueeze(1).to(dtype)


def _dwconv_table(conv: CausalDWConv) -> torch.Tensor:
    S, D = conv.state_len, conv.weight.shape[1]
    with torch.no_grad():
        table = torch.zeros(S + 1, D, dtype=conv.weight.dtype, device=conv.weight.device)
        for j in range(conv.kernel):
            table[S - j * conv.dilation] = conv.weight[j]
        if conv.norm is None and not conv.act:
            table[S] += 1.0
    return table


def _dwconv_decode(conv: CausalDWConv, table: torch.Tensor):
    fold = conv.norm is None and not conv.act

    def forward(x, state, seg):
        u = conv.norm(x) if conv.norm is not None else x
        ext = torch.cat([state if state.dtype == u.dtype else state.to(u.dtype), u], dim=1)
        out = (ext * table.to(ext.dtype)).sum(dim=1, keepdim=True)
        new_state = ext[:, 1:]
        if fold:
            return out, new_state
        if conv.act:
            out = F.silu(out)
        return x + out, new_state
    return forward


def _engram_hash_matrix(eg: NSNGramMemory) -> torch.Tensor:
    S = eg.max_n - 1
    cols = []
    for oi, n in enumerate(eg.orders):
        col = torch.zeros(S + 1, dtype=torch.long, device=eg.mult.device)
        for k in range(n):
            col[S - k] = eg.mult[oi, k]
        cols += [col] * eg.heads_per_order
    return torch.stack(cols, dim=1)


def _engram_hash_decode(eg: NSNGramMemory, mat: torch.Tensor):
    def hash_indices(ids_ext, T, seg):
        return (torch.remainder(ids_ext @ mat, eg.moduli) + eg.offsets).unsqueeze(1)
    return hash_indices


class NSDecodeStep(nn.Module):
    def __init__(self, model: NSForCausalLM, max_len: int = DECODE_MAX_LEN, rotary: str = "auto"):
        super().__init__()
        self.model = model.eval()
        c = model.config
        if rotary == "auto":
            rotary = "gqa" if gqa_rotary_ok(c) else "table"
        if rotary not in ("gqa", "table"):
            raise ValueError(f"rotary 只能是 auto／gqa／table：{rotary}")
        if rotary == "gqa" and not gqa_rotary_ok(c):
            raise ValueError(f"rotary_dim={c.rotary_dim} 不符合 GroupQueryAttention 的 cos/sin cache 限制")
        if max_len > c.max_position_embeddings:
            raise ValueError(f"max_len {max_len} > max_position_embeddings {c.max_position_embeddings}")
        self.rotary, self.max_len = rotary, max_len
        self.local = kv_windows(c)
        self.specs = state_specs(model, "shared")
        inv = model.model.rotary.inv_freq
        if rotary == "gqa" or self.local:
            freqs = torch.arange(max_len, dtype=torch.float32)[:, None] * inv
            self.register_buffer("cos_cache", freqs.cos())
            self.register_buffer("sin_cache", freqs.sin())
        if rotary == "table":
            self.table = _RotaryTable(inv, max_len)
        self.convs = [mod for mod in model.modules() if isinstance(mod, CausalDWConv)]
        for k, conv in enumerate(self.convs):
            self.register_buffer(f"dwconv_table_{k}", _dwconv_table(conv))
        self.engrams = [layer.engram for layer in model.model.layers if layer.engram is not None]
        for k, eg in enumerate(self.engrams):
            self.register_buffer(f"engram_hash_{k}", _engram_hash_matrix(eg))

    def forward(self, input_ids: torch.Tensor, total_len: torch.Tensor, *states: torch.Tensor):
        c = self.model.config
        H, Hkv, hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        st = {s.name: t for s, t in zip(self.specs, states)}
        small = {k: v for k, v in st.items() if not k.startswith("past_")}
        presents: Dict[str, torch.Tensor] = {}
        total32 = total_len.to(torch.int32)
        seqlens_k, total_scalar = total32 - 1, total32.reshape(())
        scale = 1.0 / float(hd) ** 0.5
        inner = self.model.model
        layers = inner.layers

        def make_impl(i, rope):
            cs = (self.cos_cache, self.sin_cache) if rope else ()

            def impl(q, k, v):
                out, pk, pv = _GroupQueryAttention.apply(
                    q.reshape(1, 1, H * hd), k.reshape(1, 1, Hkv * hd), v.reshape(1, 1, Hkv * hd),
                    st[f"past_key.{i}"], st[f"past_value.{i}"], seqlens_k, total_scalar, H, Hkv, scale, *cs)
                presents[f"past_key.{i}"], presents[f"past_value.{i}"] = pk, pv
                return out.reshape(1, H, 1, hd)
            return impl

        masks = {W: _local_mask(W, 1, total_len - 1, input_ids.device) for W in set(self.local.values())}
        position_ids = (total_len - 1).reshape(1, 1)

        def make_local(i, W, rope):
            attend = _local_attention(i, W, st, presents, masks[W], scale)
            if not rope:
                return attend

            def impl(q, k, v):
                q = _RotaryEmbedding.apply(q, position_ids, self.cos_cache, self.sin_cache, H, c.rotary_dim)
                k = _RotaryEmbedding.apply(k, position_ids, self.cos_cache, self.sin_cache, Hkv, c.rotary_dim)
                return attend(q, k, v)
            return impl

        saved = [(a.manual, a.use_rope, a.attn_impl) for a in (layer.self_attn for layer in layers)]
        saved_rotary = inner.rotary
        convs = self.convs
        try:
            for k, conv in enumerate(convs):
                conv.forward = _dwconv_decode(conv, getattr(self, f"dwconv_table_{k}"))
            for k, eg in enumerate(self.engrams):
                eg.hash_indices = _engram_hash_decode(eg, getattr(self, f"engram_hash_{k}"))
            for i, layer in enumerate(layers):
                a = layer.self_attn
                a.manual = True
                if i in self.local:
                    a.attn_impl = make_local(i, self.local[i], a.use_rope)
                    a.use_rope = False
                    continue
                a.attn_impl = make_impl(i, a.use_rope and self.rotary == "gqa")
                if self.rotary == "gqa":
                    a.use_rope = False
            inner.rotary = _NoRotary() if self.rotary == "gqa" else self.table
            hidden = inner.run(input_ids, position_ids, [None] * len(layers), None, False, small, None)
        finally:
            for conv in convs:
                conv.__dict__.pop("forward", None)
            for eg in self.engrams:
                eg.__dict__.pop("hash_indices", None)
            for layer, (m, r, impl) in zip(layers, saved):
                layer.self_attn.manual, layer.self_attn.use_rope, layer.self_attn.attn_impl = m, r, impl
            inner.rotary = saved_rotary
        logits = self.model.lm_head(hidden.reshape(1, c.hidden_size))
        presents.update(small)
        return (logits, *[presents[s.name] for s in self.specs])


def export_decode_onnx(model: NSForCausalLM, path: Path, max_len: int = DECODE_MAX_LEN, opset: int = 18,
                       rotary: str = "auto") -> Dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    step = NSDecodeStep(model, max_len, rotary)
    ids = torch.randint(1, model.config.vocab_size, (1, 1))
    trace_len = min(max_len, DECODE_TRACE_LEN)
    ex = []
    for s in step.specs:
        shape = tuple(trace_len if d == -2 else d for d in s.shape)
        ex.append(torch.zeros(shape, dtype=s.dtype) if s.dtype != torch.long else torch.ones(shape, dtype=torch.long))
    in_names = ["input_ids", "total_len"] + [f"in.{s.name}" for s in step.specs]
    out_names = ["logits"] + [f"out.{s.name}" for s in step.specs]
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        torch.onnx.export(step, (ids, torch.tensor([4], dtype=torch.long), *ex), str(path), input_names=in_names,
                          output_names=out_names, opset_version=opset, dynamo=False, do_constant_folding=True,
                          external_data=True, custom_opsets={"com.microsoft": 1})
    simplify_static_graph(path, [s.name for s in step.specs if -2 in s.shape])
    return {"file": path.name, "max_len": max_len, "rotary": step.rotary, "kv": "dynamic"}


def _static_shapes(m) -> Dict[str, List[int]]:
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import helper

    probe = onnx.ModelProto()
    probe.CopyFrom(m)
    have = {o.name for o in probe.graph.output}
    for n in probe.graph.node:
        for o in n.output:
            if o and o not in have:
                probe.graph.output.append(helper.ValueInfoProto(name=o))
                have.add(o)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    sess = ort.InferenceSession(probe.SerializeToString(), so, providers=["CPUExecutionProvider"])
    feeds = {}
    for i in sess.get_inputs():
        dt = np.int64 if "int64" in i.type else np.float32
        feeds[i.name] = np.ones(i.shape, dtype=dt) if i.name == "total_len" else np.zeros(i.shape, dtype=dt)
    names = [o.name for o in sess.get_outputs()]
    shapes = {n: list(v.shape) for n, v in zip(names, sess.run(None, feeds))}
    shapes.update({i.name: list(i.shape) for i in sess.get_inputs()})
    shapes.update({t.name: list(t.dims) for t in m.graph.initializer})
    return shapes


def simplify_static_graph(path: Path, free_kv: Sequence[str] = ()) -> Dict[str, int]:
    import onnx
    from onnx import helper, numpy_helper

    path = Path(path)
    m = onnx.load(str(path))
    m = onnx.shape_inference.infer_shapes(m)
    g = m.graph
    shapes = _static_shapes(m)
    graph_outputs = {o.name for o in g.output}
    stats = {"to_reshape": 0, "merged": 0, "identity": 0}
    import numpy as np
    made: set = set()

    def const_shape(dims: List[int]) -> str:
        name = f"ns_static_shape_{'x'.join(map(str, dims))}"
        if name not in made:
            g.initializer.append(numpy_helper.from_array(np.array(dims, dtype=np.int64), name))
            made.add(name)
        return name

    for n in g.node:
        if n.op_type == "Reshape" and n.output[0] in shapes:
            n.input[1] = const_shape(shapes[n.output[0]])
    for n in [n for n in g.node if n.op_type == "Shape" and n.input[0] in shapes]:
        attrs = {a.name: a.i for a in n.attribute}
        dims = shapes[n.input[0]][attrs.get("start", 0):attrs.get("end", None)]
        g.initializer.append(numpy_helper.from_array(np.array(dims, dtype=np.int64), n.output[0]))
        g.node.remove(n)
        stats["shape_folded"] = stats.get("shape_folded", 0) + 1
    while True:
        used_now = {x for n in g.node for x in n.input} | graph_outputs
        dead = [n for n in g.node if not any(o in used_now for o in n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    for i, n in enumerate(list(g.node)):
        if n.op_type not in ("Transpose", "Unsqueeze", "Squeeze") or n.output[0] not in shapes \
                or n.input[0] not in shapes:
            continue
        if n.op_type == "Transpose":
            perm = next((list(a.ints) for a in n.attribute if a.name == "perm"), None)
            src = shapes[n.input[0]]
            if perm is None or [p for p in perm if src[p] != 1] != [d for d in range(len(src)) if src[d] != 1]:
                continue
        new = helper.make_node("Reshape", [n.input[0], const_shape(shapes[n.output[0]])], [n.output[0]],
                               name=(n.name or f"node{i}") + "_as_reshape")
        g.node.remove(n)
        g.node.insert(i, new)
        stats["to_reshape"] += 1
    changed = True
    while changed:
        changed = False
        consumers: Dict[str, List] = {}
        for n in g.node:
            for x in n.input:
                consumers.setdefault(x, []).append(n)
        producer = {o: n for n in g.node for o in n.output}
        for n in list(g.node):
            if n.op_type != "Reshape":
                continue
            p = producer.get(n.input[0])
            if p is not None and p.op_type == "Reshape" and len(consumers.get(p.output[0], [])) == 1 \
                    and p.output[0] not in graph_outputs and n.output[0] in shapes:
                n.input[0] = p.input[0]
                n.input[1] = const_shape(shapes[n.output[0]])
                g.node.remove(p)
                stats["merged"] += 1
                changed = True
                break
            if n.output[0] not in graph_outputs and shapes.get(n.input[0]) is not None \
                    and shapes.get(n.input[0]) == shapes.get(n.output[0]):
                for c in consumers.get(n.output[0], []):
                    for j, x in enumerate(c.input):
                        if x == n.output[0]:
                            c.input[j] = n.input[0]
                g.node.remove(n)
                stats["identity"] += 1
                changed = True
                break
    used = {x for n in g.node for x in n.input}
    for t in [t for t in g.initializer if t.name not in used]:
        g.initializer.remove(t)
    alive = used | {o for n in g.node for o in n.output}
    for vi in [vi for vi in g.value_info if vi.name not in alive]:
        g.value_info.remove(vi)
    for vi in g.value_info:
        if vi.name in shapes and vi.type.HasField("tensor_type"):
            dims = vi.type.tensor_type.shape.dim
            del dims[:]
            for d in shapes[vi.name]:
                dims.add().dim_value = d
    free = {f"in.{n}" for n in free_kv} | {f"out.{n}" for n in free_kv}
    kv_users = [n.op_type for n in g.node if any(x in free for x in n.input)]
    if any(op != "GroupQueryAttention" for op in kv_users):
        raise ValueError(f"KV 緩衝除了 GroupQueryAttention 還被這些運算用到，長度不能放開：{sorted(set(kv_users))}")
    for vi in [vi for vi in g.value_info if vi.name in free]:
        g.value_info.remove(vi)
    for io in list(g.input) + list(g.output):
        if io.name in free:
            dim = io.type.tensor_type.shape.dim[2]
            dim.Clear()
            dim.dim_param = KV_DIM
    onnx.save_model(m, str(path), save_as_external_data=m.ByteSize() > 1_800_000_000,
                    location=path.name + ".data")
    return stats


def export_onnx(model: NSForCausalLM, path: Path, opset: int = 18, kv: str = "concat",
                decode_max_len: Optional[int] = None) -> Path:
    path = Path(path)
    if decode_max_len and kv != "shared":
        raise ValueError("decode 靜態圖只支援 kv='shared'")
    path.parent.mkdir(parents=True, exist_ok=True)
    step = NSOnnxStep(model, kv)
    specs = step.specs
    T_ex, P_ex, M_ex = 4, 3, 16
    ids = torch.randint(1, model.config.vocab_size, (1, T_ex))
    ex = []
    for s in specs:
        shape = tuple(P_ex if d == -1 else M_ex if d == -2 else d for d in s.shape)
        ex.append(torch.zeros(shape, dtype=s.dtype) if s.dtype != torch.long else torch.ones(shape, dtype=torch.long))
    extra_in = ["total_len"] if step.needs_total_len else []
    extra_ex = [torch.tensor([P_ex + T_ex], dtype=torch.long)] if step.needs_total_len else []
    in_names = ["input_ids"] + extra_in + [f"in.{s.name}" for s in specs]
    out_names = ["logits"] + [f"out.{s.name}" for s in specs]
    dyn = {"input_ids": {1: "T"}}
    for s in specs:
        if -1 in s.shape:
            dyn[f"in.{s.name}"] = {2: "P"}
            dyn[f"out.{s.name}"] = {2: "P_plus_T"}
        elif -2 in s.shape:
            dyn[f"in.{s.name}"] = {2: "kv_buffer"}
            dyn[f"out.{s.name}"] = {2: "kv_buffer"}
    try:
        with torch.no_grad(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
            torch.onnx.export(step, (ids, *extra_ex, *ex), str(path), input_names=in_names, output_names=out_names,
                              dynamic_axes=dyn, opset_version=opset, dynamo=False, do_constant_folding=True,
                              external_data=True, custom_opsets={"com.microsoft": 1} if kv == "shared" else None)
    finally:
        for layer in model.model.layers:
            layer.self_attn.manual = False
            layer.self_attn.attn_impl = None
    extra = None
    if decode_max_len:
        extra = {"decode": export_decode_onnx(model, path.parent / DECODE_ONNX, decode_max_len, opset)}
    write_export_meta(model, path.parent, kv, extra)
    return path


FLOAT_DATA = "model.onnx.data"
TYPED_FIELDS = ("float_data", "int32_data", "int64_data", "double_data", "uint64_data", "string_data")


def mark_quant(out_dir: Path, quant: str) -> None:
    meta_path = Path(out_dir) / EXPORT_META
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["quant"] = quant
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def _to_external(t, location: str, offset: int, raw: bytes) -> None:
    import onnx
    from onnx.external_data_helper import set_external_data

    for f in TYPED_FIELDS:
        t.ClearField(f)
    t.raw_data = raw
    set_external_data(t, location=location, offset=offset, length=len(raw))
    t.ClearField("raw_data")
    t.data_location = onnx.TensorProto.EXTERNAL


def share_float_weights(out_dir: Path, min_bytes: int = 1024) -> Dict[str, int]:
    import hashlib

    import onnx
    from onnx import numpy_helper

    out_dir = Path(out_dir)
    meta = json.loads((out_dir / EXPORT_META).read_text(encoding="utf-8"))
    pre_path = out_dir / "model.onnx"
    pre = onnx.load(str(pre_path))
    (out_dir / FLOAT_DATA).unlink(missing_ok=True)
    onnx.save_model(pre, str(pre_path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=FLOAT_DATA, size_threshold=min_bytes)
    del pre
    counts = {"shared": 0, "own": 0}
    dec = meta.get("decode")
    if not dec or not (out_dir / dec["file"]).exists():
        return counts
    blob = (out_dir / FLOAT_DATA).read_bytes()
    where: Dict[Tuple, Tuple[int, int]] = {}
    for t in onnx.load(str(pre_path), load_external_data=False).graph.initializer:
        if t.data_location == onnx.TensorProto.EXTERNAL:
            info = {e.key: e.value for e in t.external_data}
            off, n = int(info.get("offset", 0)), int(info["length"])
            where.setdefault((t.data_type, tuple(t.dims), hashlib.sha256(blob[off:off + n]).digest()), (off, n))
    dec_path = out_dir / dec["file"]
    own_name = dec["file"] + ".data"
    dm = onnx.load(str(dec_path))
    with open(out_dir / own_name, "wb") as own:
        for t in dm.graph.initializer:
            raw = t.raw_data if t.HasField("raw_data") else numpy_helper.to_array(t).tobytes()
            if len(raw) < min_bytes:
                continue
            hit = where.get((t.data_type, tuple(t.dims), hashlib.sha256(raw).digest()))
            if hit:
                _to_external(t, FLOAT_DATA, hit[0], raw)
                counts["shared"] += 1
            else:
                _to_external(t, own_name, own.tell(), raw)
                own.write(raw)
                counts["own"] += 1
    if not counts["own"]:
        (out_dir / own_name).unlink()
    onnx.save_model(dm, str(dec_path))
    return counts


def link_shared_initializers(out_dir: Path, min_bytes: int = 1 << 20) -> List[Dict]:
    import numpy as np
    import onnx
    from onnx import helper

    out_dir = Path(out_dir)
    meta_path = out_dir / EXPORT_META
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    dec = meta.get("decode")
    shared: List[Dict] = []
    if dec and (out_dir / dec["file"]).exists():
        pre = onnx.load(str(out_dir / "model.onnx"), load_external_data=False)
        dm = onnx.load(str(out_dir / dec["file"]), load_external_data=False)

        def uses(m):
            u: Dict[str, List] = {}
            for n in m.graph.node:
                for i, x in enumerate(n.input):
                    u.setdefault(x, []).append((n.op_type, i))
            return u

        def raw(t) -> Optional[bytes]:
            if t.data_location != onnx.TensorProto.EXTERNAL:
                return t.raw_data or None
            info = {e.key: e.value for e in t.external_data}
            with open(out_dir / info["location"], "rb") as f:
                f.seek(int(info.get("offset", 0)))
                return f.read(int(info["length"]))

        pu, du = uses(pre), uses(dm)
        dinit = {t.name: t for t in dm.graph.initializer}
        for t in pre.graph.initializer:
            if t.name not in dinit or t.data_location != onnx.TensorProto.EXTERNAL:
                continue
            info = {e.key: e.value for e in t.external_data}
            consumers = pu.get(t.name, []) + du.get(t.name, [])
            if int(info["length"]) < min_bytes or not consumers or any(c != ("Gather", 0) for c in consumers):
                continue
            if raw(t) != raw(dinit[t.name]):
                continue
            shared.append({"name": t.name, "file": info["location"], "offset": int(info.get("offset", 0)),
                           "length": int(info["length"]), "shape": list(t.dims),
                           "dtype": np.dtype(helper.tensor_dtype_to_np_dtype(t.data_type)).name})
    meta["shared_initializers"] = shared
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return shared


def write_export_meta(model: NSForCausalLM, out_dir: Path, kv: str, extra: Optional[Dict] = None) -> Path:
    c = model.config
    specs = state_specs(model, kv)
    states = []
    for s in specs:
        e = {"name": s.name, "shape": list(s.shape), "dtype": "int64" if s.dtype == torch.long else "float32"}
        if s.window:
            e["window"] = s.window
        states.append(e)
    needs_total = kv == "shared" or any(s.window for s in specs)
    meta = {"format": "ns-onnx/1", "kv": kv, "max_position_embeddings": c.max_position_embeddings,
            "pad_token_id": int(c.pad_token_id or 0), "eos_token_id": c.eos_token_id,
            "inputs": ["input_ids", "total_len"] if needs_total else ["input_ids"],
            "layer_windows": [c.layer_window(i) for i in range(c.num_hidden_layers)],
            "states": states}
    meta.update(extra or {})
    p = Path(out_dir) / EXPORT_META
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


class OrtRunner:
    def __init__(self, onnx_path: Path, model_for_specs: NSForCausalLM, threads: int = 2, kv: str = "concat",
                 max_len: int = 256):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.kv = kv
        self.specs = state_specs(model_for_specs, kv)
        self.init = {k: v.numpy() for k, v in initial_states(model_for_specs, kv, max_len).items()}
        self.needs_total_len = any(i.name == "total_len" for i in self.sess.get_inputs())

    def step(self, ids, states, total_len: Optional[int] = None):
        feeds = {"input_ids": ids}
        if self.needs_total_len:
            import numpy as np
            if total_len is None:
                raise ValueError("這個模型要 total_len（這一步結束後的上下文長度）")
            feeds["total_len"] = np.array([total_len], dtype=np.int64)
        feeds.update({f"in.{s.name}": states[s.name] for s in self.specs})
        outs = self.sess.run(None, feeds)
        return outs[0], {s.name: o for s, o in zip(self.specs, outs[1:])}
