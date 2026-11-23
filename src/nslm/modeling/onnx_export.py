"""NS 架構 → ONNX（RK3399 部署格式）。

設計：
- 單一圖同時處理 prefill（T>1）與 decode（T=1）。prefill 可以分段餵（chunked prefill），每段都接在前面的快取後面。
- 所有狀態都是明確的 I/O：每層的 KV、Canon 卷積狀態、Engram 的前幾個 token id 與卷積狀態。
- 只輸出最後一個位置的 logits，prefill 時不必算整個 LM head。
- 兩種 KV 快取格式（`kv`）：
  - `concat`：只用標準 ONNX 運算。KV 的長度＝目前上下文，每一步把新的 K/V 串接上去。
    缺點是每一步都要重新配置並複製整份快取。
  - `shared`：attention 用 ORT 的 `com.microsoft::GroupQueryAttention`。KV 是固定長度的緩衝，長度由執行端決定。
    執行端用 IOBinding 把同一塊緩衝同時綁成輸入與輸出，ORT 就會就地寫入新的 K/V，不再重新配置或複製。
    多一個輸入 `total_len`（int64 [1]）＝這一步結束後的上下文長度。
- shared 格式可以另外匯出單 token decode 專用的靜態圖 `decode.onnx`（NSDecodeStep）：batch 1、長度 1、KV 緩衝長度固定，
  輸入輸出與 model.onnx 相同。所有形狀都是常數、RoPE 用預先算好的表，ORT 每步要跑的節點數少了 3–4 倍
  （RK3399 上 decode 的成本主要是每個節點的固定開銷）。prefill 仍用 model.onnx，兩張圖共用同一組狀態緩衝。
- 量化後才會出現 com.microsoft 的 MatMulNBits、DynamicQuantizeMatMul 等運算。
- 局部:全域注意力（attn_window>0，2026-11-21）：局部層（config.layer_window(i)>0）只看最近 W 個 token（含自己），
  它的 KV 狀態固定只留 W−1 個位置（形狀 [1,Hkv,W−1,hd]，沒有動態維度）。每一步把新的 K/V 接在後面
  （W−1+T 個）算 attention，再留下最後 W−1 個當新狀態（位移緩衝；只用 Concat／Slice 等標準運算，
  兩種 kv 格式與 decode.onnx 都一樣）。全域層照舊（concat 串接、shared 用 GroupQueryAttention）。
  一開始還沒填滿的位置用位置遮罩擋掉（位置 = 總長−T−(W−1)+j < 0），所以局部狀態不用清空。
  需要知道目前位置：有局部層的 concat 圖也多一個 `total_len` 輸入（語意和 shared 相同）。
  執行端照 ns_export.json 的形狀分辨：有動態維度（-1／-2）的是會長大的全域 KV，其餘（局部 KV、Canon、Engram）
  是固定大小的小狀態。局部 KV 丟掉了視窗以外的位置，所以這種模型不能任意截斷（只能快照還原）。
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_ns import CausalDWConv, NSForCausalLM, NSNGramMemory, apply_partial_rope, grouped_attention

KV_MODES = ("concat", "shared")
EXPORT_META = "ns_export.json"
DECODE_ONNX = "decode.onnx"
DECODE_MAX_LEN = 2048


@dataclass
class StateSpec:
    name: str
    shape: Tuple[int, ...]  # -1：concat 模式的動態上下文長度；-2：shared 模式的緩衝長度（執行端決定）
    dtype: torch.dtype
    window: int = 0         # 局部層的 KV：注意力視窗 W（狀態長度固定 W−1）；0＝全域層或不是 KV

    @property
    def is_kv(self) -> bool:
        return self.name.startswith("past_")

    @property
    def grows(self) -> bool:
        """會隨上下文長大的狀態（全域層的 KV）；其餘狀態的大小固定。"""
        return any(d < 0 for d in self.shape)


def kv_windows(config, windowed: bool = True) -> Dict[int, int]:
    """{層: 視窗 W}，只列局部層。windowed=False：當成全部是全域層（KV 整段保留；只給 eager 的 concat 用）。"""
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
    """匯出成 `com.microsoft::GroupQueryAttention`；eager 時用同樣語意的參考實作（固定長度 KV 緩衝）。

    q [B,T,H·hd]、k／v [B,T,Hkv·hd]、past_k／past_v [B,Hkv,M,hd]、seqlens_k int32 [B]（＝總長−1）、
    total int32 純量（＝總長）。回傳 out [B,T,H·hd]、present_k、present_v（與 past 同形）。
    cos／sin（[M, rot/2]，可省略）：交給 GroupQueryAttention 自己做 RoPE（do_rotary＝1，非交錯，只轉前 rot 維），
    位置＝總長−T 起算；q、k 進來時還沒旋轉。
    """

    @staticmethod
    def forward(ctx, q, k, v, past_k, past_v, seqlens_k, total, num_heads: int, kv_heads: int, scale: float,
                cos=None, sin=None):
        B, T, _ = q.shape
        hd = past_k.shape[-1]
        n = int(total.reshape(-1)[0])
        P = n - T
        qq, kk = q.view(B, T, num_heads, hd), k.view(B, T, kv_heads, hd)
        if cos is not None:
            c, s = cos[P:n], sin[P:n]                                   # [T, rot/2]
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
    """局部層的遮罩 [1,1,T,W−1+T]（True＝可看）。key＝[狀態裡前 W−1 個位置, 這一段的 T 個]，第 j 個的位置是
    P−(W−1)+j；第 t 個 query 的位置是 P+t。可看＝因果、距離 < W、位置 ≥ 0（開頭還沒填滿的狀態）。
    P：這一段之前的上下文長度（int 或 int64 [1]）。"""
    t = torch.arange(T, device=device)[:, None]
    j = torch.arange(W - 1 + T, device=device)[None, :]
    return ((j >= t) & (j < t + W) & (j + P >= W - 1))[None, None]


def _local_attention(i: int, W: int, st: Dict[str, torch.Tensor], presents: Dict[str, torch.Tensor],
                     mask: torch.Tensor, scale: float):
    """局部層的 attention（NSAttention.attn_impl 的簽名：q [B,H,T,hd]、k／v [B,Hkv,T,hd]，已做 RoPE）：
    把新的 K/V 接在 W−1 個舊位置後面算，新狀態＝最後 W−1 個（固定負索引，ONNX 裡是常數 Slice）。"""
    def impl(q, k, v):
        kk = torch.cat([st[f"past_key.{i}"], k], dim=2)
        vv = torch.cat([st[f"past_value.{i}"], v], dim=2)
        presents[f"past_key.{i}"], presents[f"past_value.{i}"] = kk[:, :, -(W - 1):], vv[:, :, -(W - 1):]
        return grouped_attention(q, kk, vv, mask, False, scale)
    return impl


class NSOnnxStep(nn.Module):
    """一步推論：(input_ids[, total_len], *states) → (logits, *new_states)。eager 執行也可以直接當推論引擎用。

    total_len（int64 [1]，＝這一步結束後的上下文長度）：shared 一定有；concat 只有在有局部層時才有（needs_total_len）。
    window_kv=False（只限 concat）：局部層的 KV 也整段保留、由 NSAttention 自己套帶狀遮罩（結果相同、可以任意截斷；
    PyTorch 的 TorchEngine 用這個）。匯出一律用 True。
    """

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
        impls = {}                                                             # 層 → attn_impl
        if total_len is not None:
            P = total_len.reshape(1) - T                                        # int64 [1]
            position_ids = (torch.arange(T, device=input_ids.device) + P).unsqueeze(0)
            masks = {W: _local_mask(W, T, P, input_ids.device) for W in set(self.local.values())}
            for i, W in self.local.items():
                impls[i] = _local_attention(i, W, st, presents, masks[W], scale)
        if self.kv == "shared":
            total32 = total_len.to(torch.int32)
            seqlens_k, total_scalar = total32 - 1, total32.reshape(())

            def make_impl(i):
                def impl(q, k, v):                                             # q [B,H,T,hd]、k／v [B,Hkv,T,hd]
                    B = q.shape[0]
                    flat = lambda t: t.transpose(1, 2).reshape(B, T, t.shape[1] * c.head_dim)  # noqa: E731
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
            if glob:                                                            # 全域層：位置從它的 KV 長度來
                Pg = st[f"past_key.{glob[0]}"].shape[2]
                q_pos = torch.arange(T, device=input_ids.device) + Pg
                if total_len is None:
                    position_ids = q_pos.unsqueeze(0)
                k_pos = torch.arange(Pg + T, device=input_ids.device)
                mask = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)).unsqueeze(0).unsqueeze(0)  # [1,1,T,P+T]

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
    """匯出成 `com.microsoft::RotaryEmbedding`（非交錯、只轉前 rot 維），一個節點做完 RoPE；eager 用同樣語意的參考實作。
    decode 圖的局部層用它：照模型原本的寫法（切片、rotate_half、串接），每個張量要 9 個節點。
    x [B,H,S,hd]、position_ids int64 [B,S]、cos／sin [M, rot/2]（和 GroupQueryAttention 的 cache 相同）。
    ORT 1.31 實測：4D 輸入、partial rotary（rot < hd）都和 apply_partial_rope 一致（誤差 ~1e-7）。"""

    @staticmethod
    def forward(ctx, x, position_ids, cos, sin, num_heads: int, rot: int):
        c, s = cos[position_ids], sin[position_ids]                     # [B,S,rot/2]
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
    """ORT GroupQueryAttention 自己做 RoPE 的條件：cos/sin cache 第二維（rot/2）是 8 的倍數，且 rot ≤ head_dim。"""
    half = config.rotary_dim // 2
    return half > 0 and half % 8 == 0 and 2 * half <= config.head_dim


class _NoRotary(nn.Module):
    def forward(self, position_ids, dtype):
        return None, None


class _RotaryTable(nn.Module):
    """預先算好每個位置的 cos/sin（[M, rot]），用位置查表；算法與 NSRotary 相同（fp32 位置 × inv_freq），數值逐位元一致。"""

    def __init__(self, inv_freq: torch.Tensor, max_len: int):
        super().__init__()
        freqs = torch.arange(max_len, dtype=torch.float32)[:, None] * inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos())
        self.register_buffer("sin", emb.sin())

    def forward(self, position_ids, dtype):                       # position_ids [1,1] → [1,1,1,rot]
        return self.cos[position_ids].unsqueeze(1).to(dtype), self.sin[position_ids].unsqueeze(1).to(dtype)


def _dwconv_table(conv: CausalDWConv) -> torch.Tensor:
    """單 token 版 CausalDWConv 的權重表 [S+1,D]：第 S−j·dil 列＝第 j 個 tap，沒有 tap 的列是 0；
    沒有 norm／act 時殘差併進位移 0 那一列（與 CausalDWConv 的 fold 相同）。"""
    S, D = conv.state_len, conv.weight.shape[1]
    with torch.no_grad():
        table = torch.zeros(S + 1, D, dtype=conv.weight.dtype, device=conv.weight.device)
        for j in range(conv.kernel):
            table[S - j * conv.dilation] = conv.weight[j]
        if conv.norm is None and not conv.act:
            table[S] += 1.0
    return table


def _dwconv_decode(conv: CausalDWConv, table: torch.Tensor):
    """CausalDWConv 的單 token 版本：y = Σ_j w_j · ext[S − j·dil]，寫成 (ext × 權重表).sum(1)。
    ext＝[狀態, 新的一步]，[1,S+1,D]。圖裡只剩 Concat、Mul、ReduceSum、Slice，原本的 Transpose→Conv→Transpose 不見了。"""
    fold = conv.norm is None and not conv.act

    def forward(x, state, seg):                                    # x [1,1,D]、state [1,S,D]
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
    """Engram 雜湊的乘數矩陣 [S+1, heads]（int64）：第 j 欄＝第 j 個 head 所屬階數的乘數，放在 token 對應的列。"""
    S = eg.max_n - 1
    cols = []
    for oi, n in enumerate(eg.orders):
        col = torch.zeros(S + 1, dtype=torch.long, device=eg.mult.device)
        for k in range(n):
            col[S - k] = eg.mult[oi, k]
        cols += [col] * eg.heads_per_order
    return torch.stack(cols, dim=1)


def _engram_hash_decode(eg: NSNGramMemory, mat: torch.Tensor):
    """單 token 的 Engram 雜湊：mix＝ids_ext @ 乘數矩陣（一個 int64 MatMul），取代逐階、逐 head 的切片與乘加。
    整數運算，結果與 NSNGramMemory.hash_indices 逐位元相同（乘積 < 2^57，三項相加不會溢位）。"""
    def hash_indices(ids_ext, T, seg):                             # ids_ext [1, S+1] → [1,1,heads]
        return (torch.remainder(ids_ext @ mat, eg.moduli) + eg.offsets).unsqueeze(1)
    return hash_indices


class NSDecodeStep(nn.Module):
    """單 token decode 專用的靜態圖：batch 1、長度 1、KV 緩衝固定 max_len。

    (input_ids [1,1], total_len [1], *states) → (logits [1,V], *new_states)，狀態順序與 shared 格式相同。
    和 NSOnnxStep(kv="shared") 走同一段模型程式（匯出期間暫時換掉幾個方法，結束後還原），差別：
    - 所有形狀都是常數：ORT 能把 Shape／Gather／Concat 這類算形狀的節點全部常數折疊掉；
      匯出後再用 simplify_static_graph 把只搬動長度 1 維度的 Transpose 換成 Reshape 並合併。
    - RoPE 不在圖裡算：`gqa` 把預先算好的 cos/sin 表交給 GroupQueryAttention 自己旋轉（位置由 total_len 推得），
      零個額外節點；head_dim 不符合 ORT 限制時用 `table`，以 total_len−1 查表（一個 Gather），再照原本的方式旋轉。
    - T＝1 時 [1,H,1,hd] 與 [1,1,H·hd] 記憶體排列相同，attention 前後只要 Reshape，不需要 Transpose。
    - Canon／Engram 卷積：(狀態＋新的一步) × 預先排好的權重表再加總，取代 Transpose→Conv→Transpose。
    - Engram 雜湊：一個 int64 MatMul 算出所有 head 的雜湊，取代逐階、逐 head 的切片與乘加。
    - 局部層（attn_window>0）：不走 GroupQueryAttention，KV 狀態固定 [1,Hkv,W−1,hd]（見 _local_attention）；
      RoPE 用 com.microsoft::RotaryEmbedding（q、k 各一個節點；照模型原本的寫法每層要 18 個節點，
      90M 的 18 個局部層讓短上下文的 decode 慢了約 20%）。
    """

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
        if rotary == "gqa" or self.local:                          # 局部層用 RotaryEmbedding，cache 格式相同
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

            def impl(q, k, v):                                       # q [1,H,1,hd]、k／v [1,Hkv,1,hd]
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

            def impl(q, k, v):                                       # q、k 進來時還沒旋轉（use_rope 暫時關掉）
                q = _RotaryEmbedding.apply(q, position_ids, self.cos_cache, self.sin_cache, H, c.rotary_dim)
                k = _RotaryEmbedding.apply(k, position_ids, self.cos_cache, self.sin_cache, Hkv, c.rotary_dim)
                return attend(q, k, v)
            return impl

        saved = [(a.manual, a.use_rope, a.attn_impl) for a in (layer.self_attn for layer in layers)]
        saved_rotary = inner.rotary
        convs = self.convs
        try:
            for k, conv in enumerate(convs):                          # 只蓋掉這個實例的方法，結束後刪掉
                conv.forward = _dwconv_decode(conv, getattr(self, f"dwconv_table_{k}"))
            for k, eg in enumerate(self.engrams):
                eg.hash_indices = _engram_hash_decode(eg, getattr(self, f"engram_hash_{k}"))
            for i, layer in enumerate(layers):
                a = layer.self_attn
                a.manual = True
                if i in self.local:
                    a.attn_impl = make_local(i, self.local[i], a.use_rope)
                    a.use_rope = False                                # 交給 RotaryEmbedding 旋轉
                    continue
                a.attn_impl = make_impl(i, a.use_rope and self.rotary == "gqa")
                if self.rotary == "gqa":
                    a.use_rope = False                                # 交給 GroupQueryAttention 旋轉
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
    """匯出單 token decode 的靜態圖（不寫 ns_export.json）；回傳要寫進 ns_export.json 的 `decode` 欄位。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    step = NSDecodeStep(model, max_len, rotary)
    ids = torch.randint(1, model.config.vocab_size, (1, 1))
    ex = []
    for s in step.specs:
        shape = tuple(max_len if d == -2 else d for d in s.shape)
        ex.append(torch.zeros(shape, dtype=s.dtype) if s.dtype != torch.long else torch.ones(shape, dtype=torch.long))
    in_names = ["input_ids", "total_len"] + [f"in.{s.name}" for s in step.specs]
    out_names = ["logits"] + [f"out.{s.name}" for s in step.specs]
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        torch.onnx.export(step, (ids, torch.tensor([4], dtype=torch.long), *ex), str(path), input_names=in_names,
                          output_names=out_names, opset_version=opset, dynamo=False, do_constant_folding=True,
                          external_data=True, custom_opsets={"com.microsoft": 1})
    simplify_static_graph(path)
    return {"file": path.name, "max_len": max_len, "rotary": step.rotary}


def _static_shapes(m) -> Dict[str, List[int]]:
    """每個張量的實際形狀。onnx 的形狀推論過了 Engram／Canon 會丟失維度，而圖的形狀全是常數，
    所以直接用 ORT 跑一次（不優化，所有中間張量都設成輸出）量出來。"""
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


def simplify_static_graph(path: Path) -> Dict[str, int]:
    """形狀全部固定的圖：把只搬動長度 1 維度的 Transpose／Unsqueeze／Squeeze 換成 Reshape，合併連續的 Reshape，
    刪掉形狀不變的 Reshape。ORT 不會自己做這件事；decode 圖每層因此少約 8 個節點（例如 q 的
    view→transpose→RMSNorm→transpose→reshape 只剩 Reshape→RMSNorm→Reshape）。回傳各項處理的數量。"""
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

    # 0. 算形狀的節點：Reshape 的目標形狀直接換成常數，Shape 節點換成常數，之後沒人用的 Shape→Gather→Concat 鏈刪掉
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
    # 1. 只搬動長度 1 維度的 Transpose、以及 Unsqueeze／Squeeze → Reshape（輸出形狀已知）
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
    # 2. Reshape(Reshape(x)) → Reshape(x)（中間結果沒有別人用）；3. 形狀不變的 Reshape 直接接上輸入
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
    alive = used | {o for n in g.node for o in n.output}             # 形狀都沒變，只留還存在的張量（量化需要型別）
    for vi in [vi for vi in g.value_info if vi.name not in alive]:
        g.value_info.remove(vi)
    for vi in g.value_info:                                          # 換成量到的固定形狀
        if vi.name in shapes and vi.type.HasField("tensor_type"):
            dims = vi.type.tensor_type.shape.dim
            del dims[:]
            for d in shapes[vi.name]:
                dims.add().dim_value = d
    onnx.save_model(m, str(path), save_as_external_data=m.ByteSize() > 1_800_000_000,
                    location=path.name + ".data")
    return stats


def export_onnx(model: NSForCausalLM, path: Path, opset: int = 18, kv: str = "concat",
                decode_max_len: Optional[int] = None) -> Path:
    """匯出 fp32 ONNX，並在旁邊寫一份 ns_export.json，讓執行端知道怎麼餵狀態。

    decode_max_len（只限 kv="shared"）：另外匯出單 token decode 的靜態圖 decode.onnx（KV 緩衝固定這個長度），
    執行端 decode 時改用它，prefill 仍用 model.onnx。
    有局部層（attn_window>0）時，局部層的 KV 狀態固定 W−1 個位置，concat 圖也多一個 total_len 輸入（見檔頭說明）。
    """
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
            # _GroupQueryAttention 的 eager 參考實作會把 total 轉成 int；匯出時它被 symbolic 取代，不影響圖
            warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
            torch.onnx.export(step, (ids, *extra_ex, *ex), str(path), input_names=in_names, output_names=out_names,
                              dynamic_axes=dyn, opset_version=opset, dynamo=False, do_constant_folding=True,
                              external_data=True, custom_opsets={"com.microsoft": 1} if kv == "shared" else None)
    finally:
        for layer in model.model.layers:  # 匯出用的手寫 attention 不留在原模型上
            layer.self_attn.manual = False
            layer.self_attn.attn_impl = None
    extra = None
    if decode_max_len:
        extra = {"decode": export_decode_onnx(model, path.parent / DECODE_ONNX, decode_max_len, opset)}
    write_export_meta(model, path.parent, kv, extra)
    return path


def link_shared_initializers(out_dir: Path, min_bytes: int = 1 << 20) -> List[Dict]:
    """在 ns_export.json 記下 model.onnx 與 decode.onnx 共有、只給 Gather 當查表用的大型權重（embedding、Engram 表）
    在外部資料檔裡的位置。執行端映射一份交給兩個 session（SessionOptions.add_initializer），不然兩個 session
    各自映射自己的檔案，查到的列會各佔一份記憶體。
    MatMul 權重不共用：ORT 載入時會把它們重排成各自的內部格式，共用原始權重反而多一份。
    要在量化（或其他改寫）之後呼叫；model.onnx 沒有外部資料檔（例如 fp32 小模型）時不共用。回傳寫入的清單。"""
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
    """ns_export.json。states 的 shape：-1／-2＝會長大的全域 KV（concat 的上下文長度／shared 的緩衝長度）；
    沒有負數的是固定大小的狀態。局部層的 KV 多一個 `window`（W，狀態長度 W−1）。
    layer_windows：每一層的視窗（0＝全域層）；inputs：model.onnx 的輸入（有局部層的 concat 圖也要 total_len）。"""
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
    """最小的 ORT 生成迴圈（測試與量測用）；完整的推論引擎（含 IOBinding、分段 prefill）在 nslm.runtime。"""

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
