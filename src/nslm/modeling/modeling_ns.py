"""NS（長門櫻）架構：PyTorch 實作，相容 transformers（PreTrainedModel＋GenerationMixin＋DynamicCache）。

狀態（state）有三種，三條路徑共用同一套元件程式碼：
- 訓練：整段序列，可帶 segment_ids 做文件隔離打包（attention、Canon、Engram 都不跨文件）。
- HF 推論：KV 存在 DynamicCache，Canon／Engram 的小狀態存在 cache.ns_states（dict）。
- ONNX 匯出：所有狀態都是明確的輸入／輸出張量（見 onnx_export.py），runtime 不需要 Python 物件。
"""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache, GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_ns import NSConfig, engram_moduli

States = Dict[str, torch.Tensor]


# ----------------------------------------------------------------------------- 基礎元件
def _fast_path(x: torch.Tensor) -> bool:
    """CUDA 上、非 ONNX 匯出時走融合／varlen 實作；CPU、匯出、增量解碼走原本的參考實作（兩者數值等價）。"""
    return x.is_cuda and not torch.onnx.is_in_onnx_export()


def _amp_dtype(t: torch.Tensor) -> torch.dtype:
    dev = t.device.type
    return torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else t.dtype


class NSRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _fast_path(x):
            # 融合 kernel（fp32 計算）。autocast 下直接輸出 autocast dtype：後面的 q／k／v／gate／MLP 各個 linear
            # 原本都會各自把 fp32 輸出再轉一次 bf16，數值完全相同、只是重複轉換。殘差流仍是 fp32。
            xx = x if x.dtype == self.weight.dtype else x.to(self.weight.dtype)
            y = F.rms_norm(xx, (xx.shape[-1],), self.weight, self.eps)
            return y.to(torch.get_autocast_dtype("cuda")) if torch.is_autocast_enabled("cuda") else y
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def seg_shift_masks(segment_ids: Optional[torch.Tensor], max_shift: int) -> Optional[torch.Tensor]:
    """回傳 [B, T, max_shift+1] bool：位置 t 與 t-j 是否屬於同一文件（j 超出序列開頭為 False）。"""
    if segment_ids is None:
        return None
    B, T = segment_ids.shape
    cols = [torch.ones_like(segment_ids, dtype=torch.bool)]
    for j in range(1, max_shift + 1):
        prev = F.pad(segment_ids, (j, 0), value=-1)[:, :T]
        cols.append(prev == segment_ids)
    return torch.stack(cols, dim=-1)


def _boundary_fix(seg: torch.Tensor, kernel: int, dilation: int):
    """seg：seg_shift_masks 的 [B,T,S+1]。找出「有 tap 會讀到其他文件」的位置（每篇文件開頭 S 個以內），
    回傳 (扁平位置 [n], 各 tap 的來源位置 [n,K], 各 tap 是否同文件 [n,K])；沒有這種位置時回傳 None。
    nonzero 會同步 GPU，所以快取在 seg 物件上，同一次 forward 的所有層共用。"""
    cache = getattr(seg, "_ns_fix", None)
    if cache is None:
        cache = {}
        seg._ns_fix = cache
    key = (kernel, dilation)
    if key not in cache:
        B, T, _ = seg.shape
        t_idx = torch.arange(T, device=seg.device)
        shifts = [j * dilation for j in range(kernel)]
        anybad = torch.zeros(B, T, dtype=torch.bool, device=seg.device)
        for s in shifts[1:]:
            anybad |= (~seg[..., s]) & (t_idx >= s)
        pos = anybad.reshape(-1).nonzero(as_tuple=True)[0]
        if pos.numel() == 0:
            cache[key] = None
        else:
            sh = torch.tensor(shifts, device=seg.device)
            valid = seg.reshape(B * T, -1)[pos][:, sh]                       # [n,K]
            src = torch.where(valid, pos[:, None] - sh[None, :], pos[:, None])  # 無效 tap 指向自己（會被 where 選成 0）
            cache[key] = (pos, src, valid)
    return cache[key]


class CausalDWConv(nn.Module):
    """殘差式因果 depthwise 卷積：y = x + act(conv(norm(x)))；以「狀態串接＋位移相加」實作，
    訓練、增量解碼與 ONNX 匯出走同一段程式，無資料相依分支。"""

    def __init__(self, dim: int, kernel: int, dilation: int = 1, pre_norm: bool = False, act: bool = False, eps: float = 1e-6):
        super().__init__()
        self.kernel, self.dilation = kernel, dilation
        self.state_len = (kernel - 1) * dilation
        self.weight = nn.Parameter(torch.zeros(kernel, dim))  # 0 初始化 → 起始時為恆等映射
        self.norm = NSRMSNorm(dim, eps) if pre_norm else None
        self.act = act

    def _fast(self, u: torch.Tensor, seg: Optional[torch.Tensor]) -> torch.Tensor:
        """一次 depthwise conv1d 算完所有 tap，再扣掉跨文件邊界的少數 tap（每篇文件只有前 S 個位置）。"""
        B, T, D = u.shape
        K, dil, S = self.kernel, self.dilation, self.state_len
        cdt = _amp_dtype(u)
        w = self.weight.flip(0).t().unsqueeze(1).to(cdt)        # [D,1,K]：conv 的第 k 個 tap ↔ 位移 (K-1-k)·dil
        y = F.conv1d(u.to(cdt).transpose(1, 2), w, padding=S, dilation=dil, groups=D)[..., :T].transpose(1, 2)
        if seg is None or S == 0:
            return y
        fix = _boundary_fix(seg, K, dil)
        if fix is None:
            return y
        pos, src, valid = fix
        # 邊界附近的位置只用同一篇文件的 tap 重算後覆寫（不是「算進去再扣掉」：那樣會留下取決於前一篇文件的捨入殘差）
        uf = u.reshape(B * T, D).to(cdt)
        g = uf.index_select(0, src.reshape(-1)).view(-1, K, D)
        g = torch.where(valid[..., None], g, torch.zeros((), dtype=g.dtype, device=g.device))
        val = (g * self.weight.to(cdt)[None]).sum(1)                     # tap j 的位移 = j·dil，與 self.weight[j] 對應
        return y.reshape(B * T, D).index_copy(0, pos, val.to(y.dtype)).view(B, T, D)  # autocast 會把 sum 升成 fp32

    def forward(self, x: torch.Tensor, state: Optional[torch.Tensor], seg: Optional[torch.Tensor]
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        u = self.norm(x) if self.norm is not None else x
        if state is None and T > 1 and _fast_path(u):
            out = self._fast(u, seg)
            if self.act:
                out = F.silu(out)
            S = self.state_len
            new_state = u[:, T - S:] if T >= S else F.pad(u, (0, 0, S - T, 0))
            return x + out, new_state
        if state is None:
            state = u.new_zeros(B, self.state_len, D)
        ext = torch.cat([state if state.dtype == u.dtype else state.to(u.dtype), u], dim=1)  # 同型別時不留 Cast 節點
        S = self.state_len
        if seg is None:
            # 增量解碼與 ONNX 匯出：一個 depthwise Conv（左側脈絡由 state 提供，不用 padding，輸出剛好 T 個位置）。
            # 逐 tap 切片在 ONNX 裡每個切片都帶一串依動態長度計算的 Shape／Gather／Slice，24 層加起來上千個小節點，
            # 在 RK3399 上讓 decode 慢了 14–16%；Conv 版每組只剩 Concat、Transpose、Conv、Transpose、Slice。
            w = self.weight.flip(0).t().unsqueeze(1)                 # [D,1,K]：第 k 個 tap ↔ 位移 (K-1-k)·dil
            w = w if w.dtype == ext.dtype else w.to(ext.dtype)
            fold = self.norm is None and not self.act
            if fold:  # y = x + conv(x)：殘差等於位移 0 的 tap 權重加 1，少一個 Add 節點（權重運算在 ORT 裡會被常數折疊）
                w = w + torch.tensor([0.0] * (self.kernel - 1) + [1.0], dtype=w.dtype, device=w.device).view(1, 1, -1)
            out = F.conv1d(ext.transpose(1, 2), w, dilation=self.dilation, groups=D).transpose(1, 2)
            if fold:
                return out, (ext[:, -S:] if S > 0 else ext[:, :0])
        else:
            out = None
            for j in range(self.kernel):
                s = j * self.dilation
                xs = ext[:, S - s: S - s + T]
                if s > 0:
                    xs = xs * seg[..., s:s + 1].to(xs.dtype)
                term = xs * self.weight[j]
                out = term if out is None else out + term
        if self.act:
            out = F.silu(out)
        new_state = ext[:, -S:] if S > 0 else ext[:, :0]  # 固定的負索引：ONNX 裡不需要算長度
        return x + out, new_state


class NSRotary(nn.Module):
    def __init__(self, config: NSConfig):
        super().__init__()
        rot = config.rotary_dim
        inv = 1.0 / (config.rope_theta ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot))
        self.register_buffer("inv_freq", inv, persistent=True)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq  # [B, T, rot/2]
        emb = torch.cat([freqs, freqs], dim=-1)[:, None]          # [B, 1, T, rot]
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot = cos.shape[-1]
    xr, xp = x[..., :rot], x[..., rot:]
    return torch.cat([xr * cos + _rotate_half(xr) * sin, xp], dim=-1)


class NSMLP(nn.Module):
    def __init__(self, config: NSConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ----------------------------------------------------------------------------- Attention
KVUpdate = Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]


def _varlen_supported(device: torch.device) -> bool:
    """mem-efficient varlen kernel：sm80 以上支援 bf16；Turing（T4、1660 Ti，sm75）只有 fp16／fp32。"""
    amp = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
    return not (amp == torch.bfloat16 and torch.cuda.get_device_capability(device)[0] < 8)


class VarlenInfo:
    """打包訓練的文件邊界：cu_seqlens（展平 B×T 後每篇文件的起點）與最長文件長度。"""

    def __init__(self, cu: torch.Tensor, max_len: int, segment_ids: Optional[torch.Tensor] = None):
        self.cu, self.max_len = cu, max_len
        self.segment_ids = segment_ids          # 局部層（滑動視窗）要用：varlen kernel 沒有視窗，改走 windowed_attention

    @staticmethod
    def from_segments(segment_ids: torch.Tensor) -> "VarlenInfo":
        B, T = segment_ids.shape
        change = torch.ones_like(segment_ids, dtype=torch.bool)
        change[:, 1:] = segment_ids[:, 1:] != segment_ids[:, :-1]
        starts = change.reshape(-1).nonzero(as_tuple=True)[0]
        cu = torch.cat([starts, starts.new_tensor([B * T])]).to(torch.int32)
        return VarlenInfo(cu, int((cu[1:] - cu[:-1]).max().item()), segment_ids)


class _VarlenCausalAttn(torch.autograd.Function):
    """mem-efficient attention 的 varlen 模式（custom_mask_type=1：因果、從每篇文件左上角起算）。
    Windows 版 PyTorch 沒有編入 flash attention，但有這個 kernel（nested tensor 的 SDPA 也是走它）。"""

    @staticmethod
    def forward(ctx, q, k, v, cu, max_len: int, scale: float):
        out, lse, seed, off, _, _ = torch.ops.aten._efficient_attention_forward(
            q, k, v, None, cu, cu, max_len, max_len, 0.0, 1, True, scale=scale)
        ctx.save_for_backward(q, k, v, out, lse, cu, seed, off)
        ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, g):
        q, k, v, out, lse, cu, seed, off = ctx.saved_tensors
        dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
            g.contiguous(), q, k, v, None, out, cu, cu, ctx.max_len, ctx.max_len, lse, 0.0, seed, off, 1, False,
            scale=ctx.scale)
        return dq, dk, dv, None, None, None


class NSAttention(nn.Module):
    def __init__(self, config: NSConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.H, self.Hkv, self.hd = config.num_attention_heads, config.num_key_value_heads, config.head_dim
        d = config.hidden_size
        self.q_proj = nn.Linear(d, self.H * self.hd, bias=False)
        self.k_proj = nn.Linear(d, self.Hkv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, self.Hkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.H * self.hd, d, bias=False)
        self.q_norm = NSRMSNorm(self.hd, config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = NSRMSNorm(self.hd, config.rms_norm_eps) if config.qk_norm else None
        self.use_rope = config.uses_rope(layer_idx)
        self.gate_kind = config.attn_gate
        if self.gate_kind == "headwise":
            self.gate_proj = nn.Linear(d, self.H, bias=False)
        elif self.gate_kind == "elementwise":
            self.gate_proj = nn.Linear(d, self.H * self.hd, bias=False)
        self.value_residual = config.value_residual and layer_idx > 0
        if self.value_residual:
            self.v_lambda = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.window = config.layer_window(layer_idx)   # >0：局部層，只看最近 window 個 token（含自己）
        self.manual = False  # ONNX 匯出時設為 True，避免 SDPA 的匯出差異
        # 匯出用：整段 attention（含 KV 快取）交給外部實作，例如 ORT 的 GroupQueryAttention；簽名 (q, k, v) → [B,H,T,hd]
        self.attn_impl: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None

    def forward(self, x, cos, sin, v_first, kv_update: KVUpdate, mask: Optional[torch.Tensor], is_causal: bool):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.H, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.Hkv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.Hkv, self.hd).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.use_rope:
            q, k = apply_partial_rope(q, cos, sin), apply_partial_rope(k, cos, sin)
        if self.layer_idx == 0:
            v_first = v
        elif self.value_residual:
            v = self.v_lambda[0] * v + self.v_lambda[1] * v_first
        if self.attn_impl is not None:
            return self._gated_out(self.attn_impl(q, k, v), x), v_first
        k, v = kv_update(k, v)
        rep = self.H // self.Hkv
        if self.window:
            W, S = self.window, k.shape[2]
            whole = S == T and not self.manual and not torch.onnx.is_in_onnx_export()
            if isinstance(mask, VarlenInfo) or (mask is None and whole and T > W):
                # 整段（訓練、評估）：分塊算，記憶體 T×2W。文件隔離用 segment_ids
                cdt = _amp_dtype(q)
                seg = mask.segment_ids if isinstance(mask, VarlenInfo) else None
                out = windowed_attention(q.to(cdt), k.to(cdt), v.to(cdt), W, seg)
                return self._gated_out(out, x), v_first
            if mask is None and T == 1:
                k, v = k[:, :, -W:], v[:, :, -W:]          # 逐 token 解碼：只留視窗內的 KV 來算
            elif S > W:
                qp = torch.arange(S - T, S, device=q.device)[:, None]
                kp = torch.arange(S, device=q.device)[None, :]
                win = (kp <= qp) & (qp - kp < W)           # [T,S]
                mask = win[None, None] if mask is None else mask & win
                is_causal = False
        if isinstance(mask, VarlenInfo):
            cdt = _amp_dtype(q)
            if rep > 1:
                k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
            flat = lambda t: t.to(cdt).transpose(1, 2).reshape(1, B * T, self.H, self.hd)  # noqa: E731
            out = _VarlenCausalAttn.apply(flat(q), flat(k), flat(v), mask.cu, mask.max_len, 1.0 / math.sqrt(self.hd))
            out = out.view(B, T, self.H, self.hd)
            if self.gate_kind == "headwise":
                out = out * torch.sigmoid(self.gate_proj(x)).unsqueeze(-1)
            elif self.gate_kind == "elementwise":
                out = out * torch.sigmoid(self.gate_proj(x)).view(B, T, self.H, self.hd)
            return self.o_proj(out.reshape(B, T, self.H * self.hd)), v_first
        if self.manual:
            out = grouped_attention(q, k, v, mask, is_causal, 1.0 / math.sqrt(self.hd))
        else:
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal and mask is None)
        return self._gated_out(out, x), v_first

    def _gated_out(self, out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """out: [B,H,T,hd] → 門控 → o_proj。"""
        B, T, _ = x.shape
        if self.gate_kind == "headwise":
            out = out * torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)
        elif self.gate_kind == "elementwise":
            out = out * torch.sigmoid(self.gate_proj(x)).view(B, T, self.H, self.hd).transpose(1, 2)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, self.H * self.hd))


def grouped_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor], is_causal: bool,
                      scale: float) -> torch.Tensor:
    """手寫 attention（ONNX 匯出與 CPU 推論用）。GQA 不複製 K/V：同一組的 query head 疊在一起，和共用的 K/V 相乘。

    q: [B,H,T,hd]；k、v: [B,Hkv,S,hd]；mask: bool，可廣播成 [B,1,T,S]（True＝可看）。回傳 [B,H,T,hd]。
    舊版用 repeat_interleave 把 K/V 複製成 H 份；decode 時每一步都要多搬 (H/Hkv - 1) 份整個快取。
    """
    B, H, T, hd = q.shape
    Hkv, S = k.shape[1], k.shape[2]
    rep = H // Hkv
    att = (q.reshape(B, Hkv, rep * T, hd) @ k.transpose(-1, -2)) * scale          # [B,Hkv,rep·T,S]
    if mask is None and is_causal and T > 1:
        mask = torch.ones(T, S, dtype=torch.bool, device=q.device).tril(S - T)
    if mask is not None:
        att = att.view(B, Hkv, rep, T, S).masked_fill(~mask.unsqueeze(-3), torch.finfo(att.dtype).min)
        att = att.view(B, Hkv, rep * T, S)
    out = torch.softmax(att.float(), dim=-1).to(q.dtype) @ v                     # [B,Hkv,rep·T,hd]
    return out.view(B, H, T, hd)


def windowed_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int,
                       segment_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
    """滑動視窗注意力（整段序列、沒有 KV 快取）：每個位置只看自己和前面 window−1 個位置裡、同一篇文件的 token。

    q: [B,H,T,hd]；k、v: [B,Hkv,T,hd]；segment_ids: [B,T]（None＝整列是同一篇）。回傳 [B,H,T,hd]。
    把序列切成每塊 window 個位置，每塊的 query 只和「前一塊＋自己這塊」的 key 相乘：記憶體是 T×2·window，不是 T×T，
    32K 的訓練視窗也放得下。結果和「T×T 遮罩＝因果 & 距離 < window & 同文件」的注意力相同。
    """
    B, H, T, hd = q.shape
    W = window
    rep = H // k.shape[1]
    if rep > 1:
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    if segment_ids is None:
        seg = torch.zeros(B, T, dtype=torch.long, device=q.device)
    else:
        seg = segment_ids - segment_ids.amin()             # 文件編號 ≥0；−1、−2 留給「序列開頭之前」與「補齊的尾巴」
    pad = (-T) % W
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        seg = F.pad(seg, (0, pad), value=-2)
    nb = (T + pad) // W

    def blocks(t: torch.Tensor) -> torch.Tensor:            # [B,H,nb·W,hd] → [B,nb,H,W,hd]
        return t.reshape(B, H, nb, W, hd).transpose(1, 2)

    def with_prev(t: torch.Tensor, dim: int, fill: float) -> torch.Tensor:     # 每塊前面接上前一塊（第一塊接 fill）
        first = torch.full_like(t[:, :1], fill)
        return torch.cat([torch.cat([first, t[:, :-1]], dim=1), t], dim=dim)

    qb = blocks(q)
    kk, vv = with_prev(blocks(k), 3, 0.0), with_prev(blocks(v), 3, 0.0)       # [B,nb,H,2W,hd]
    sb = seg.view(B, nb, W)
    sk = with_prev(sb, 2, -1)                                                  # [B,nb,2W]
    i = torch.arange(W, device=q.device)[:, None]
    j = torch.arange(2 * W, device=q.device)[None, :]
    band = (j > i) & (j <= i + W)                            # key j 的位置＝塊起點 − W + j；要 0 ≤ (i + W − j) < W
    mask = band[None, None] & (sb[..., :, None] == sk[..., None, :])           # [B,nb,W,2W]
    out = F.scaled_dot_product_attention(qb.reshape(B * nb, H, W, hd), kk.reshape(B * nb, H, 2 * W, hd),
                                         vv.reshape(B * nb, H, 2 * W, hd), attn_mask=mask.view(B * nb, 1, W, 2 * W))
    return out.view(B, nb, H, W, hd).transpose(1, 2).reshape(B, H, nb * W, hd)[:, :, :T]


# ----------------------------------------------------------------------------- N-gram 記憶（Engram 式）
class NSNGramMemory(nn.Module):
    """以 token ID 的 2/3-gram 雜湊查表，經 hidden-state 條件閘門融入殘差流。

    decode 時每個 token 只讀 (階數×head) 列 → 增加容量但幾乎不增加記憶體頻寬與計算。
    雜湊：mix = Σ_k tok_{t-k} * m_k（多項式雜湊；Engram 原作用 XOR，但舊版 ONNX 匯出器不支援，
    改用 Mul/Add/Mod 三種最基本的 int64 運算），idx = mix mod p_h（每個 head 一個不重複質數）。
    乘數 < 2^40、token id < 2^17、最多 3 項相加 → < 2^59，不會溢位 int64，PyTorch 與 ONNX 結果逐位元一致。
    """

    def __init__(self, config: NSConfig, slot: int, moduli: List[List[int]]):
        super().__init__()
        d = config.hidden_size
        self.orders = list(config.engram_orders)
        self.max_n = max(self.orders)
        self.pad_id = int(config.pad_token_id or 0)
        e = config.engram_head_dim
        sizes = [p for per_order in moduli for p in per_order]
        offsets, acc = [], 0
        for p in sizes:
            offsets.append(acc)
            acc += p
        self.table = nn.Embedding(acc, e)
        self.register_buffer("moduli", torch.tensor(sizes, dtype=torch.long), persistent=True)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=True)
        rng = random.Random(config.engram_seed + 10007 * slot)
        mult = [[rng.randrange(1, 1 << 40) | 1 for _ in range(self.max_n)] for _ in self.orders]
        self.register_buffer("mult", torch.tensor(mult, dtype=torch.long), persistent=True)
        self.heads_per_order = config.engram_heads_per_order
        mem_dim = len(sizes) * e
        self.key_proj = nn.Linear(mem_dim, d, bias=False)
        self.value_proj = nn.Linear(mem_dim, d, bias=False)
        self.key_norm = NSRMSNorm(d, config.rms_norm_eps)
        self.query_norm = NSRMSNorm(d, config.rms_norm_eps)
        self.scale = 1.0 / math.sqrt(d)
        k = config.engram_conv_kernel
        self.conv = CausalDWConv(d, k, dilation=self.max_n, pre_norm=True, act=True) if k > 1 else None

    def hash_indices(self, ids_ext: torch.Tensor, T: int, seg: Optional[torch.Tensor]) -> torch.Tensor:
        S = self.max_n - 1
        cols = []
        for oi, n in enumerate(self.orders):
            mix = None
            for k in range(n):
                tok = ids_ext[:, S - k: S - k + T]
                if seg is not None and k > 0:
                    tok = torch.where(seg[..., k], tok, torch.full_like(tok, self.pad_id))
                term = tok * self.mult[oi, k]
                mix = term if mix is None else mix + term
            for h in range(self.heads_per_order):
                j = oi * self.heads_per_order + h
                cols.append(torch.remainder(mix, self.moduli[j]) + self.offsets[j])
        return torch.stack(cols, dim=-1)

    def forward(self, h: torch.Tensor, input_ids: torch.Tensor, prev_ids: Optional[torch.Tensor],
                conv_state: Optional[torch.Tensor], seg: Optional[torch.Tensor]):
        B, T, _ = h.shape
        if prev_ids is None:
            prev_ids = torch.full((B, self.max_n - 1), self.pad_id, dtype=torch.long, device=input_ids.device)
        ids_ext = torch.cat([prev_ids, input_ids], dim=1)
        emb = self.table(self.hash_indices(ids_ext, T, seg)).flatten(-2)          # [B, T, mem_dim]
        g = (self.key_norm(self.key_proj(emb)) * self.query_norm(h)).sum(-1, keepdim=True) * self.scale
        g = torch.sigmoid(torch.sign(g) * torch.sqrt(g.abs().clamp_min(1e-6)))
        value = g * self.value_proj(emb)
        new_conv = conv_state
        if self.conv is not None:
            value, new_conv = self.conv(value, conv_state, seg)
        return value, ids_ext[:, ids_ext.shape[1] - (self.max_n - 1):], new_conv


# ----------------------------------------------------------------------------- Decoder
class NSDecoderLayer(nn.Module):
    def __init__(self, config: NSConfig, layer_idx: int, engram: Optional[NSNGramMemory]):
        super().__init__()
        self.idx = layer_idx
        d = config.hidden_size
        self.engram = engram
        self.input_layernorm = NSRMSNorm(d, config.rms_norm_eps)
        self.post_attention_layernorm = NSRMSNorm(d, config.rms_norm_eps)
        self.canon_a = CausalDWConv(d, config.canon_kernel) if "A" in config.canon else None
        self.canon_c = CausalDWConv(d, config.canon_kernel) if "C" in config.canon else None
        self.self_attn = NSAttention(config, layer_idx)
        self.mlp = NSMLP(config)

    def forward(self, h, input_ids, cos, sin, v_first, kv_update, mask, is_causal, st: States, seg):
        i = self.idx
        if self.engram is not None:
            mem, st[f"eg_prev.{i}"], st[f"eg_conv.{i}"] = self.engram(h, input_ids, st.get(f"eg_prev.{i}"),
                                                                     st.get(f"eg_conv.{i}"), seg)
            h = h + mem
        x = self.input_layernorm(h)
        if self.canon_a is not None:
            x, st[f"canon_a.{i}"] = self.canon_a(x, st.get(f"canon_a.{i}"), seg)
        a, v_first = self.self_attn(x, cos, sin, v_first, kv_update, mask, is_causal)
        h = h + a
        y = self.post_attention_layernorm(h)
        if self.canon_c is not None:
            y, st[f"canon_c.{i}"] = self.canon_c(y, st.get(f"canon_c.{i}"), seg)
        return h + self.mlp(y), v_first


class NSPreTrainedModel(PreTrainedModel):
    config_class = NSConfig
    config: NSConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["NSDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_sdpa = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0.0, std)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, 0.0, std)
        elif isinstance(module, NSRMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, CausalDWConv):
            nn.init.zeros_(module.weight)
        elif isinstance(module, NSAttention) and module.value_residual:
            with torch.no_grad():
                module.v_lambda.fill_(0.5)

    def _post_init_scaling(self):
        scaled = self.config.initializer_range / math.sqrt(2 * self.config.num_hidden_layers)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, 0.0, scaled)
            elif name.endswith("engram.value_proj.weight"):
                nn.init.zeros_(p)  # 記憶分支起始為 0，不干擾早期訓練


class NSModel(NSPreTrainedModel):
    def __init__(self, config: NSConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        moduli = engram_moduli(config)
        slots = {layer: s for s, layer in enumerate(config.engram_layers)}
        self.layers = nn.ModuleList([
            NSDecoderLayer(config, i, NSNGramMemory(config, slots[i], moduli[slots[i]]) if i in slots else None)
            for i in range(config.num_hidden_layers)])
        self.norm = NSRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary = NSRotary(config)
        shifts = [0]
        if config.canon:
            shifts.append(config.canon_kernel - 1)
        if config.engram_layers:
            n = max(config.engram_orders)
            shifts += [n - 1, max(config.engram_conv_kernel - 1, 0) * n]
        self.max_shift = max(shifts)  # 文件隔離遮罩需要往前看幾個位置
        self.gradient_checkpointing = False
        self.post_init()

    def run(self, input_ids, position_ids, kv_updates: List[KVUpdate], mask, is_causal, st: States,
            segment_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        cos, sin = self.rotary(position_ids, h.dtype)
        seg = seg_shift_masks(segment_ids, self.max_shift)
        v_first = None
        for i, layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training:
                h, v_first = torch.utils.checkpoint.checkpoint(layer, h, input_ids, cos, sin, v_first, kv_updates[i],
                                                               mask, is_causal, st, seg, use_reentrant=False)
            else:
                h, v_first = layer(h, input_ids, cos, sin, v_first, kv_updates[i], mask, is_causal, st, seg)
        return self.norm(h)


def _identity_update(k, v):
    return k, v


class NSForCausalLM(NSPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: NSConfig):
        super().__init__(config)
        self.model = NSModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
        self._post_init_scaling()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def forward(self, input_ids: torch.LongTensor, attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.LongTensor] = None, past_key_values: Optional[DynamicCache] = None,
                use_cache: Optional[bool] = None, labels: Optional[torch.LongTensor] = None,
                segment_ids: Optional[torch.LongTensor] = None, logits_to_keep: int = 0, **kwargs) -> CausalLMOutputWithPast:
        B, T = input_ids.shape
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if segment_ids is not None:
            use_cache = False  # 文件隔離打包只用於訓練
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        st: States = getattr(past_key_values, "ns_states", None) if past_key_values is not None else None
        if st is None:
            st = {}
            if past_key_values is not None:
                past_key_values.ns_states = st
        if position_ids is None:
            if segment_ids is not None:
                position_ids = _positions_from_segments(segment_ids)
            else:
                position_ids = (torch.arange(T, device=input_ids.device) + past).unsqueeze(0).expand(B, T)
        mask, is_causal = None, True
        if segment_ids is not None:
            causal = torch.ones(T, T, dtype=torch.bool, device=input_ids.device).tril()
            mask = (segment_ids[:, :, None] == segment_ids[:, None, :]) & causal
            mask = mask[:, None]
        elif past > 0 and T > 1:
            q_pos = torch.arange(T, device=input_ids.device)[:, None] + past
            mask = (torch.arange(past + T, device=input_ids.device)[None, :] <= q_pos)[None, None]
        elif past > 0:
            is_causal = False
        if past_key_values is not None and use_cache:
            updates = [(lambda k, v, i=i: past_key_values.update(k, v, i)) for i in range(self.config.num_hidden_layers)]
        else:
            updates = [_identity_update] * self.config.num_hidden_layers
        if not use_cache:
            st = {}
        hidden = self.model.run(input_ids, position_ids, updates, mask, is_causal, st, segment_ids)
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1),
                                   ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=past_key_values if use_cache else None)

    def forward_hidden(self, input_ids: torch.LongTensor, segment_ids: Optional[torch.LongTensor] = None) -> torch.Tensor:
        """訓練用：只回傳最後一層 hidden（不算整個 LM head），由 trainer 做分塊 cross-entropy。"""
        B, T = input_ids.shape
        if segment_ids is not None:
            position_ids = _positions_from_segments(segment_ids)
            if _fast_path(input_ids) and _varlen_supported(input_ids.device) and \
                    not any(l.self_attn.manual for l in self.model.layers):
                mask, is_causal = VarlenInfo.from_segments(segment_ids), True
            else:
                causal = torch.ones(T, T, dtype=torch.bool, device=input_ids.device).tril()
                mask, is_causal = ((segment_ids[:, :, None] == segment_ids[:, None, :]) & causal)[:, None], True
        else:
            position_ids = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
            mask, is_causal = None, True
        updates = [_identity_update] * self.config.num_hidden_layers
        return self.model.run(input_ids, position_ids, updates, mask, is_causal, {}, segment_ids)

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        if past_key_values is not None and past_key_values.get_seq_length() > 0:
            input_ids = input_ids[:, past_key_values.get_seq_length():]
        return {"input_ids": input_ids, "past_key_values": past_key_values, "use_cache": True,
                "logits_to_keep": kwargs.get("logits_to_keep", 0) or 1}


def _positions_from_segments(segment_ids: torch.Tensor) -> torch.Tensor:
    B, T = segment_ids.shape
    idx = torch.arange(T, device=segment_ids.device).expand(B, T)
    start = torch.zeros_like(segment_ids)
    change = torch.ones_like(segment_ids, dtype=torch.bool)
    change[:, 1:] = segment_ids[:, 1:] != segment_ids[:, :-1]
    start = torch.where(change, idx, torch.zeros_like(idx))
    start = torch.cummax(start, dim=1).values
    return idx - start


def count_parameters(model: nn.Module) -> Dict[str, int]:
    groups = {"embedding": 0, "attention": 0, "attn_gate": 0, "ffn": 0, "canon": 0, "engram_table": 0,
              "engram_other": 0, "norms_misc": 0}
    for name, p in model.named_parameters():
        n = p.numel()
        if name.endswith("embed_tokens.weight"):
            groups["embedding"] += n
        elif ".engram.table" in name:
            groups["engram_table"] += n
        elif ".engram." in name:
            groups["engram_other"] += n
        elif "gate_proj" in name and "self_attn" in name:
            groups["attn_gate"] += n
        elif ".self_attn." in name and "norm" not in name and "lambda" not in name:
            groups["attention"] += n
        elif ".mlp." in name:
            groups["ffn"] += n
        elif "canon" in name:
            groups["canon"] += n
        else:
            groups["norms_misc"] += n
    groups["total"] = sum(groups.values())
    groups["dense_per_token"] = groups["total"] - groups["engram_table"]  # decode 時每 token 要讀的參數（tied：embedding＝LM head）
    return groups
