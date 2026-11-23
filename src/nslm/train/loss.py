"""分塊融合 Linear＋Cross-Entropy（移植自 v2.0.0 的 ChunkedCrossEntropyFunction，加上每個 token 的權重）。

不物化 (N, vocab) 的完整 logits；前向時就算好 hidden 與 LM head 的梯度，反向只乘上上游梯度。
權重 w_i 用於 SFT 的分通道 loss（第 8.6 節）；預訓練時 w_i = 1（label = -100 的位置權重 0）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _compute_dtype(t: torch.Tensor) -> torch.dtype:
    dev = t.device.type
    try:
        if torch.is_autocast_enabled(dev):
            return torch.get_autocast_dtype(dev)
    except TypeError:
        pass
    return t.dtype


class _ChunkedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, token_w, chunk: int, compute_dtype=None):
        cdt = compute_dtype or _compute_dtype(hidden)
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            h = hidden.to(cdt)
            wt = weight.to(cdt)
            valid = labels != -100
            tw = torch.where(valid, token_w.float(), torch.zeros_like(token_w, dtype=torch.float32))
            denom = tw.sum().clamp_min(1e-6)
            loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
            nll_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
            # 預先算好的梯度一律存 fp32：fp16 下它們只有 ~1e-6，會落入次正規數；要等反向乘上 loss scale 後才轉回輸入 dtype
            g_h = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device) if need_h else None
            g_w = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if need_w else None
            for s in range(0, h.shape[0], chunk):
                e = min(s + chunk, h.shape[0])
                lab = labels[s:e]
                logits = F.linear(h[s:e], wt).float()
                nll = F.cross_entropy(logits, lab.clamp_min(0), reduction="none")
                nll = torch.where(valid[s:e], nll, torch.zeros_like(nll))
                nll_sum = nll_sum + nll.sum()
                loss_sum = loss_sum + (nll * tw[s:e]).sum()
                if not (need_h or need_w):
                    continue
                d = torch.softmax(logits, dim=-1)
                d.scatter_add_(1, lab.clamp_min(0).unsqueeze(1), d.new_full((e - s, 1), -1.0))
                d.mul_(tw[s:e].unsqueeze(1))          # 先不除以 denom：保持在 fp16 的正常範圍，矩陣乘法後再除
                d = d.to(cdt)
                if need_h:
                    g_h[s:e] = (d @ wt).float() / denom
                if need_w:
                    g_w.add_((d.t() @ h[s:e]).float())
            if need_w:
                g_w.div_(denom)
        ctx.save_for_backward(g_h, g_w)
        ctx.weight_dtype = weight.dtype
        ctx.hidden_dtype = hidden.dtype
        ctx.mark_non_differentiable(nll_sum)
        return loss_sum / denom, nll_sum

    @staticmethod
    def backward(ctx, grad_loss, _grad_nll):
        g_h, g_w = ctx.saved_tensors
        gh = (g_h * grad_loss).to(ctx.hidden_dtype) if g_h is not None else None
        gw = (g_w * grad_loss).to(ctx.weight_dtype) if g_w is not None else None
        return gh, gw, None, None, None, None


def chunked_cross_entropy(hidden: torch.Tensor, lm_weight: torch.Tensor, labels: torch.Tensor,
                          token_weights: torch.Tensor | None = None, chunk: int = 2048,
                          compute_dtype: torch.dtype | None = None):
    """hidden: [B,T,d]；labels: [B,T]（模型輸出位置 t 預測 labels[t+1]）。回傳（加權平均 loss、未加權 nll 總和、有效 token 數）。"""
    h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    lab = labels[:, 1:].reshape(-1)
    w = token_weights[:, 1:].reshape(-1) if token_weights is not None else torch.ones_like(lab, dtype=torch.float32)
    loss, nll_sum = _ChunkedCE.apply(h, lm_weight, lab, w, chunk, compute_dtype)
    return loss, nll_sum, int((lab != -100).sum().item())
