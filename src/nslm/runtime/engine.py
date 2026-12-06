from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

EXPORT_META = "ns_export.json"
KV_DIM = "kv_buffer"
ONNX_DEFAULT_CTX = 4096
GRAPH_SPAN_BASE = 256


def _grows(s: Dict) -> bool:
    return any(int(d) < 0 for d in s["shape"])


class ContextFull(RuntimeError):
    pass


class Engine:
    pos: int = 0
    max_len: int = 2048
    prefill_chunk: int = 64

    def reset(self) -> None:
        self.pos = 0
        self._reset()

    def feed(self, ids: Sequence[int]) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64).reshape(1, -1)
        if ids.shape[1] == 0:
            raise ValueError("feed 至少要一個 token")
        if self.pos + ids.shape[1] > self.max_len:
            raise ContextFull(f"上下文已滿：{self.pos} + {ids.shape[1]} > {self.max_len}")
        logits = None
        for s in range(0, ids.shape[1], self.prefill_chunk):
            chunk = ids[:, s:s + self.prefill_chunk]
            logits = self._step(chunk)
            self.pos += chunk.shape[1]
        return logits

    def _reset(self) -> None:
        raise NotImplementedError

    def _step(self, ids: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    can_truncate: bool = False

    def truncate(self, pos: int) -> None:
        if not 0 <= pos <= self.pos:
            raise ValueError(f"truncate 位置 {pos} 不在 0..{self.pos}")
        if pos == self.pos:
            return
        if not self.can_truncate:
            raise NotImplementedError("這個模型有 KV 以外的狀態，不能任意截斷；請用 snapshot()／restore()")
        self._truncate(pos)
        self.pos = pos

    def _truncate(self, pos: int) -> None:
        pass

    def snapshot(self) -> Dict[str, np.ndarray]:
        snap = {k: np.array(v, copy=True) for k, v in self._get_state().items()}
        snap["__pos__"] = np.array([self.pos], dtype=np.int64)
        return snap

    def restore(self, snap: Dict[str, np.ndarray]) -> None:
        pos = int(snap["__pos__"][0])
        if pos > self.max_len:
            raise ContextFull(f"快照長度 {pos} 超過上下文上限 {self.max_len}")
        self._set_state({k: v for k, v in snap.items() if k != "__pos__"}, pos)
        self.pos = pos

    def save_state(self, path) -> None:
        np.savez(str(path), **self.snapshot())

    def load_state(self, path) -> None:
        with np.load(str(path)) as z:
            self.restore({k: z[k] for k in z.files})

    def _get_state(self) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def _set_state(self, state: Dict[str, np.ndarray], pos: int) -> None:
        raise NotImplementedError


class TorchEngine(Engine):
    def __init__(self, ckpt: Path, device: Optional[str] = None, prefill_chunk: int = 256, max_len: Optional[int] = None):
        import torch

        from nslm.modeling import NSForCausalLM
        from nslm.modeling.onnx_export import NSOnnxStep, initial_states
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
        model = NSForCausalLM.from_pretrained(str(ckpt)).float()
        model.lm_head.weight = model.model.embed_tokens.weight
        self.model = model.to(self.device).eval()
        self.config = model.config
        self.step_fn = NSOnnxStep(self.model, "concat", window_kv=False)
        self._init = initial_states(self.model, "concat", windowed=False)
        self.prefill_chunk = prefill_chunk
        self.max_len = max_len or model.config.max_position_embeddings
        self.vocab_size = model.config.vocab_size
        self.reset()

    def _reset(self) -> None:
        self.states = [self._init[s.name].to(self.device) for s in self.step_fn.specs]

    def _step(self, ids: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            out = self.step_fn(self.torch.from_numpy(ids).to(self.device), *self.states)
        self.states = list(out[1:])
        return out[0][0].float().cpu().numpy()

    @property
    def can_truncate(self) -> bool:
        return all(s.grows for s in self.step_fn.specs)

    def _truncate(self, pos: int) -> None:
        self.states = [t[:, :, :pos].contiguous() for t in self.states]

    def _get_state(self) -> Dict[str, np.ndarray]:
        return {s.name: t.detach().cpu().numpy() for s, t in zip(self.step_fn.specs, self.states)}

    def _set_state(self, state: Dict[str, np.ndarray], pos: int) -> None:
        ref = self._init
        self.states = [self.torch.from_numpy(np.array(state[s.name])).to(self.device, dtype=ref[s.name].dtype)
                       for s in self.step_fn.specs]


class GraphTorchEngine(Engine):
    def __init__(self, ckpt: Path, device: Optional[str] = None, prefill_chunk: int = 256, max_len: Optional[int] = None,
                 span_base: int = GRAPH_SPAN_BASE):
        import torch

        from nslm.modeling import NSForCausalLM
        self.torch = torch
        self.device = torch.device(device or "cuda")
        if self.device.type != "cuda":
            raise ValueError("GraphTorchEngine 只支援 CUDA")
        from transformers.utils import logging as hf_logging
        hf_logging.disable_progress_bar()
        model = NSForCausalLM.from_pretrained(str(ckpt)).float()
        model.lm_head.weight = model.model.embed_tokens.weight
        c = model.config
        if c.engram_layers or c.canon:
            raise ValueError("GraphTorchEngine 只支援只有 KV 狀態的模型")
        self.model = model.to(self.device).eval()
        for layer in self.model.model.layers:
            layer.self_attn.manual = True
        self.config, self.vocab_size = c, c.vocab_size
        self.max_len = max_len or c.max_position_embeddings
        self.prefill_chunk = prefill_chunk
        self.L = c.num_hidden_layers
        self.windows = {i: c.layer_window(i) for i in range(self.L) if c.layer_window(i)}
        shape = (1, c.num_key_value_heads, self.max_len, c.head_dim)
        self.K = [torch.zeros(shape, device=self.device) for _ in range(self.L)]
        self.V = [torch.zeros(shape, device=self.device) for _ in range(self.L)]
        self.kpos = torch.arange(self.max_len, device=self.device)
        self.s_ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.s_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.spans = self._spans(span_base)
        self.graphs: Dict[int, tuple] = {}
        for span in self.spans:
            self._capture(span)
        self.reset()

    def _spans(self, base: int) -> List[int]:
        out, s = [], max(1, int(base))
        while s < self.max_len:
            out.append(s)
            s *= 2
        return out + [self.max_len]

    def _span(self, need: int) -> int:
        return next(s for s in self.spans if s >= need)

    def _forward(self, ids_t, pos_t, span: int):
        from nslm.modeling.modeling_ns import grouped_attention
        kpos = self.kpos[:span]
        mask = (kpos[None, :] <= pos_t[:, None])[None, None]
        dist = pos_t[:, None] - kpos[None, :]
        local = {W: mask & (dist < W)[None, None] for W in set(self.windows.values())}
        scale = 1.0 / float(self.config.head_dim) ** 0.5

        def make_update(i):
            def upd(k, v):
                self.K[i].index_copy_(2, pos_t, k)
                self.V[i].index_copy_(2, pos_t, v)
                return self.K[i][:, :, :span], self.V[i][:, :, :span]
            return upd

        def make_local(i, W):
            upd = make_update(i)

            def impl(q, k, v):
                kk, vv = upd(k, v)
                return grouped_attention(q, kk, vv, local[W], False, scale)
            return impl

        layers = self.model.model.layers
        try:
            for i, W in self.windows.items():
                layers[i].self_attn.attn_impl = make_local(i, W)
            h = self.model.model.run(ids_t, pos_t[None, :], [make_update(i) for i in range(self.L)], mask, False, {},
                                     None)
        finally:
            for i in self.windows:
                layers[i].self_attn.attn_impl = None
        return self.model.lm_head(h[:, -1:, :])[:, 0]

    def _capture(self, span: int) -> None:
        torch = self.torch
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), torch.no_grad():
                for _ in range(3):
                    self._forward(self.s_ids, self.s_pos, span)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                logits = self._forward(self.s_ids, self.s_pos, span)
            self.graphs[span] = (g, logits)
        except Exception:
            self.graphs.pop(span, None)

    def _reset(self) -> None:
        pass

    def _step(self, ids: np.ndarray) -> np.ndarray:
        torch = self.torch
        T = ids.shape[1]
        with torch.no_grad():
            span = self._span(self.pos + T)
            hit = self.graphs.get(span) if T == 1 else None
            if hit is not None:
                self.s_ids.fill_(int(ids[0, 0]))
                self.s_pos.fill_(self.pos)
                hit[0].replay()
                out = hit[1]
            else:
                ids_t = torch.from_numpy(np.ascontiguousarray(ids)).to(self.device)
                pos_t = torch.arange(self.pos, self.pos + T, device=self.device)
                out = self._forward(ids_t, pos_t, span)
            return out[0].float().cpu().numpy()

    can_truncate = True

    def _truncate(self, pos: int) -> None:
        pass

    def _get_state(self) -> Dict[str, np.ndarray]:
        n = self.pos
        out = {}
        for i in range(self.L):
            out[f"past_key.{i}"] = self.K[i][:, :, :n].detach().cpu().numpy()
            out[f"past_value.{i}"] = self.V[i][:, :, :n].detach().cpu().numpy()
        return out

    def _set_state(self, state: Dict[str, np.ndarray], pos: int) -> None:
        for i in range(self.L):
            self.K[i][:, :, :pos].copy_(self.torch.from_numpy(np.array(state[f"past_key.{i}"])).to(self.device))
            self.V[i][:, :, :pos].copy_(self.torch.from_numpy(np.array(state[f"past_value.{i}"])).to(self.device))


class OrtEngine(Engine):
    def __init__(self, model_dir: Path, threads: int = 2, max_len: Optional[int] = None, prefill_chunk: int = 64,
                 session_config: Optional[Dict[str, str]] = None, onnx_name: str = "model.onnx", spin: bool = True,
                 decode_graph: bool = True, pretouch: bool = True, preload_tables: int = 96 << 20):
        import onnxruntime as ort
        self.ort = ort
        self._preload_tables = int(preload_tables)
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / EXPORT_META).read_text(encoding="utf-8"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.log_severity_level = 3
        so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
        for k, v in (session_config or {}).items():
            so.add_session_config_entry(k, v)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.kv = self.meta["kv"]
        self.states_meta: List[Dict] = self.meta["states"]
        self.max_len = int(max_len or min(2048, self.meta["max_position_embeddings"]))
        dec = self.meta.get("decode") if self.kv == "shared" and decode_graph else None
        if dec and not (model_dir / dec["file"]).exists():
            dec = None
        if dec and max_len and int(max_len) > int(dec["max_len"]):
            dec = None
        kv_len = self.max_len
        if dec and dec.get("kv") == "dynamic":
            kv_len = self.max_len = int(max_len or min(ONNX_DEFAULT_CTX, int(dec["max_len"])))
            so.add_free_dimension_override_by_name(KV_DIM, kv_len)
        elif dec:
            kv_len = int(dec["max_len"])
            self.max_len = min(int(max_len), kv_len) if max_len else kv_len
        self._shared_init = self._load_shared_initializers(model_dir) if dec else {}
        for name, ov in self._shared_init.items():
            so.add_initializer(name, ov)
        self.sess = ort.InferenceSession(str(model_dir / onnx_name), so, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(model_dir / dec["file"]), so, providers=["CPUExecutionProvider"]) \
            if dec else None
        self.prefill_chunk = prefill_chunk
        self.vocab_size = int(self.sess.get_outputs()[0].shape[-1])
        self._feed_total = any(i.name == "total_len" for i in self.sess.get_inputs())
        if self.kv == "shared":
            self.io = self.sess.io_binding()
            self.logits = np.zeros((1, self.vocab_size), dtype=np.float32)
            self._ov_logits = ort.OrtValue.ortvalue_from_numpy(self.logits)
            self.kv_bufs = {}
            for s in self.states_meta:
                if _grows(s):
                    shape = [kv_len if d == -2 else d for d in s["shape"]]
                    arr = np.zeros(shape, dtype=np.float32)
                    if pretouch:
                        arr.fill(0.0)
                    self.kv_bufs[s["name"]] = (arr, ort.OrtValue.ortvalue_from_numpy(arr))
            self.small = [s for s in self.states_meta if not _grows(s)]
            self.small_bufs = [{s["name"]: np.zeros(s["shape"], dtype=np.int64 if s["dtype"] == "int64" else np.float32)
                                for s in self.small} for _ in range(2)]
            self.small_ov = [{k: ort.OrtValue.ortvalue_from_numpy(v) for k, v in b.items()} for b in self.small_bufs]
        if self.dec_sess is not None:
            self._bind_decode()
        self.reset()

    def _load_shared_initializers(self, model_dir: Path) -> Dict:
        out = {}
        self._shared_arrays = []
        for e in self.meta.get("shared_initializers", []):
            arr = np.memmap(model_dir / e["file"], dtype=np.dtype(e["dtype"]), mode="r", offset=int(e["offset"]),
                            shape=tuple(e["shape"]))
            if self._preload_tables and int(e.get("length", arr.nbytes)) <= self._preload_tables:
                self._touch(arr)
            self._shared_arrays.append(arr)
            out[e["name"]] = self.ort.OrtValue.ortvalue_from_numpy(arr)
        return out

    @staticmethod
    def _touch(arr: np.ndarray, block: int = 1 << 22) -> None:
        flat = arr.reshape(-1).view(np.uint8)
        acc = 0
        for s in range(0, flat.size, block):
            acc ^= int(flat[s:s + block:4096].sum())
        del acc

    def _bind_decode(self) -> None:
        ov = self.ort.OrtValue.ortvalue_from_numpy
        self.dec_ids = np.zeros((1, 1), dtype=np.int64)
        self.dec_total = np.zeros((1,), dtype=np.int64)
        ov_ids, ov_total = ov(self.dec_ids), ov(self.dec_total)
        self.dec_io = []
        for a in (0, 1):
            io = self.dec_sess.io_binding()
            io.bind_ortvalue_input("input_ids", ov_ids)
            io.bind_ortvalue_input("total_len", ov_total)
            for name, (_, kv) in self.kv_bufs.items():
                io.bind_ortvalue_input(f"in.{name}", kv)
                io.bind_ortvalue_output(f"out.{name}", kv)
            for s in self.small:
                io.bind_ortvalue_input(f"in.{s['name']}", self.small_ov[a][s["name"]])
                io.bind_ortvalue_output(f"out.{s['name']}", self.small_ov[1 - a][s["name"]])
            io.bind_ortvalue_output("logits", self._ov_logits)
            self.dec_io.append(io)
        self._dec_keep = (ov_ids, ov_total)

    def _fresh_small(self, s: Dict) -> np.ndarray:
        if s["dtype"] == "int64":
            return np.full(s["shape"], self.meta.get("pad_token_id", 0), dtype=np.int64)
        return np.zeros(s["shape"], dtype=np.float32)

    def _reset(self) -> None:
        if self.kv == "shared":
            self.cur = 0
            for s in self.small:
                self.small_bufs[0][s["name"]][...] = self._fresh_small(s)
            return
        self.states = {}
        for s in self.states_meta:
            if _grows(s):
                self.states[s["name"]] = np.zeros([0 if d == -1 else d for d in s["shape"]], dtype=np.float32)
            else:
                self.states[s["name"]] = self._fresh_small(s)

    def _step(self, ids: np.ndarray) -> np.ndarray:
        if self.kv == "concat":
            feeds = {"input_ids": ids, **{f"in.{k}": v for k, v in self.states.items()}}
            if self._feed_total:
                feeds["total_len"] = np.array([self.pos + ids.shape[1]], dtype=np.int64)
            outs = self.sess.run(None, feeds)
            for s, o in zip(self.states_meta, outs[1:]):
                self.states[s["name"]] = o
            return outs[0][0]
        if ids.shape[1] == 1 and self.dec_sess is not None:
            self.dec_ids[0, 0] = ids[0, 0]
            self.dec_total[0] = self.pos + 1
            self.dec_sess.run_with_iobinding(self.dec_io[self.cur])
            self.cur = 1 - self.cur
            return self.logits[0].copy()
        io, a, b = self.io, self.cur, 1 - self.cur
        io.bind_cpu_input("input_ids", ids)
        io.bind_cpu_input("total_len", np.array([self.pos + ids.shape[1]], dtype=np.int64))
        for name, (_, ov) in self.kv_bufs.items():
            io.bind_ortvalue_input(f"in.{name}", ov)
            io.bind_ortvalue_output(f"out.{name}", ov)
        for s in self.small:
            io.bind_ortvalue_input(f"in.{s['name']}", self.small_ov[a][s["name"]])
            io.bind_ortvalue_output(f"out.{s['name']}", self.small_ov[b][s["name"]])
        io.bind_ortvalue_output("logits", self._ov_logits)
        self.sess.run_with_iobinding(io)
        self.cur = b
        return self.logits[0].copy()


    @property
    def can_truncate(self) -> bool:
        return all(_grows(s) for s in self.states_meta)

    def _truncate(self, pos: int) -> None:
        if self.kv == "concat":
            for s in self.states_meta:
                if _grows(s):
                    self.states[s["name"]] = np.ascontiguousarray(self.states[s["name"]][:, :, :pos])

    def _get_state(self) -> Dict[str, np.ndarray]:
        if self.kv == "concat":
            return dict(self.states)
        out = {name: arr[:, :, :self.pos] for name, (arr, _) in self.kv_bufs.items()}
        for s in self.small:
            out[s["name"]] = self.small_bufs[self.cur][s["name"]]
        return out

    def _set_state(self, state: Dict[str, np.ndarray], pos: int) -> None:
        if self.kv == "concat":
            self.states = {k: np.array(v, copy=True) for k, v in state.items()}
            return
        for name, (arr, _) in self.kv_bufs.items():
            if pos > arr.shape[2]:
                raise ContextFull(f"快照長度 {pos} 超過 KV 緩衝 {arr.shape[2]}")
            arr[:, :, :pos] = state[name]
        self.cur = 0
        for s in self.small:
            self.small_bufs[0][s["name"]][...] = state[s["name"]]


def is_onnx_dir(path: Path) -> bool:
    path = Path(path)
    return (path / EXPORT_META).exists() and any(path.glob("*.onnx"))


def load_engine(path, backend: str = "auto", device: Optional[str] = None, threads: int = 2,
                max_len: Optional[int] = None, prefill_chunk: Optional[int] = None, spin: bool = True,
                decode_graph: bool = True) -> Engine:
    from nslm.paths import resolve_checkpoint
    path = Path(path)
    if path.suffix == ".onnx":
        path = path.parent
    if backend == "onnx" or (backend == "auto" and is_onnx_dir(path)):
        return OrtEngine(path, threads=threads, max_len=max_len, prefill_chunk=prefill_chunk or 64, spin=spin,
                         decode_graph=decode_graph)
    ckpt = resolve_checkpoint(path)
    if not (ckpt / "model.safetensors").exists():
        raise FileNotFoundError(f"{path} 裡找不到 model.safetensors 或 ONNX 匯出（{EXPORT_META}）")
    if backend in ("auto", "graph") and (device or "cuda").startswith("cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                return GraphTorchEngine(ckpt, device=device, max_len=max_len, prefill_chunk=prefill_chunk or 256)
        except ValueError:
            pass
    return TorchEngine(ckpt, device=device, max_len=max_len, prefill_chunk=prefill_chunk or 256)
