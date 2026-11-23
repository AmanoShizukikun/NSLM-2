"""NS（長門櫻）架構設定。

每個元件都可在 config 中獨立開關，供 G2 消融實驗逐項驗證；預設值是本計畫的提案組合，不是已驗證的最佳解。

元件與來源：
- 深窄 GQA decoder、RMSNorm、SwiGLU、tied embedding（MobileLLM 2402.14905）
- QK-Norm（OLMo 2 2501.00656、Qwen3 2505.09388）
- head-wise sigmoid 輸出閘門（Gated Attention 2505.06708：headwise G1 以約 1/125 參數取得多數收益）
- partial RoPE＋每 N 層一層 NoPE（GPT-NeoX；Rope to Nope and Back Again 2501.18795）
- value residual（ResFormer 2410.17897）
- Canon 層：殘差式因果 depthwise 卷積（Physics of LMs Part 4.1，2512.17351）
- 局部:全域注意力（Longformer 2004.05150、Gemma 3 2503.19786；2026-11-21 archbench 實測，docs/experiments/archbench.md）：
  每 global_every 層的最後一層看全部上文，其餘層只看最近 attn_window 個 token（含自己）。
  參數量不變；解碼時這些層的 KV 只要留視窗，RK3399 上 4K 上下文快 2 倍、32K 的 KV 少 75%
- N-gram 雜湊記憶（Engram 2601.07372、Over-Tokenized Transformer 2501.16975）：
  以查表增加容量，decode 時每個 token 只讀幾列 → 適合「頻寬受限、RAM 有餘裕」的 RK3399
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from transformers import PretrainedConfig


class NSConfig(PretrainedConfig):
    model_type = "nslm"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 768,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 4,
        head_dim: int = 64,
        intermediate_size: int = 2048,
        max_position_embeddings: int = 4096,
        rope_theta: float = 100000.0,
        partial_rotary_factor: float = 0.5,
        nope_every: int = 4,                      # 每 nope_every 層的最後一層不用 RoPE；0 = 全部用 RoPE
        rms_norm_eps: float = 1e-6,
        qk_norm: bool = True,
        attn_gate: str = "headwise",              # none | headwise | elementwise
        value_residual: bool = True,
        attn_window: int = 0,                     # >0：局部層只看最近這麼多個 token（含自己）；0 = 每層都看全部
        global_every: int = 4,                    # attn_window>0 時，每 global_every 層的最後一層是全域層（4 ＝ 局部:全域 3:1）
        canon: str = "AC",                        # 空字串 = 不用；A=attention 前、C=MLP 前
        canon_kernel: int = 4,
        engram_layers: Sequence[int] = (1, 12),   # 空 = 不用 N-gram 記憶
        engram_orders: Sequence[int] = (2, 3),
        engram_heads_per_order: int = 2,
        engram_table_size: int = 131072,          # 每個 hash head 的列數（實際取下一個質數）
        engram_head_dim: int = 64,
        engram_conv_kernel: int = 4,              # 0 = 不加 Engram 後的短卷積
        engram_seed: int = 20261108,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = True,
        pad_token_id: int = 0,
        eos_token_id=3,
        bos_token_id=None,
        use_cache: bool = True,
        **kwargs,
    ):
        if attn_gate not in ("none", "headwise", "elementwise"):
            raise ValueError(f"attn_gate 必須是 none/headwise/elementwise：{attn_gate}")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("num_attention_heads 必須是 num_key_value_heads 的倍數")
        if attn_window < 0 or global_every < 1:
            raise ValueError(f"attn_window 要 ≥0、global_every 要 ≥1：{attn_window}、{global_every}")
        if set(canon) - set("AC"):
            raise ValueError(f"canon 只支援 A、C：{canon}")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.partial_rotary_factor = partial_rotary_factor
        self.nope_every = nope_every
        self.rms_norm_eps = rms_norm_eps
        self.qk_norm = qk_norm
        self.attn_gate = attn_gate
        self.value_residual = value_residual
        self.attn_window = attn_window
        self.global_every = global_every
        self.canon = canon
        self.canon_kernel = canon_kernel
        self.engram_layers = list(engram_layers)
        self.engram_orders = list(engram_orders)
        self.engram_heads_per_order = engram_heads_per_order
        self.engram_table_size = engram_table_size
        self.engram_head_dim = engram_head_dim
        self.engram_conv_kernel = engram_conv_kernel
        self.engram_seed = engram_seed
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        super().__init__(tie_word_embeddings=tie_word_embeddings, pad_token_id=pad_token_id,
                         eos_token_id=eos_token_id, bos_token_id=bos_token_id, **kwargs)

    # ---- 衍生值 ----
    @property
    def rotary_dim(self) -> int:
        r = int(self.head_dim * self.partial_rotary_factor)
        return r - (r % 2)

    def uses_rope(self, layer_idx: int) -> bool:
        return not (self.nope_every and (layer_idx + 1) % self.nope_every == 0)

    def layer_window(self, layer_idx: int) -> int:
        """這一層的注意力視窗（0＝全域層）。"""
        if not self.attn_window or (layer_idx + 1) % self.global_every == 0:
            return 0
        return self.attn_window

    def plain_baseline(self) -> "NSConfig":
        """同骨幹、關掉所有 NS 元件的對照組（消融基準）。"""
        d = self.to_dict()
        d.update(qk_norm=True, attn_gate="none", value_residual=False, canon="", engram_layers=[],
                 partial_rotary_factor=1.0, nope_every=0, attn_window=0)
        for k in ("model_type", "transformers_version", "architectures"):
            d.pop(k, None)
        return NSConfig(**d)


def _next_prime(n: int, taken: set) -> int:
    def is_prime(x: int) -> bool:
        if x < 2:
            return False
        if x % 2 == 0:
            return x == 2
        i = 3
        while i * i <= x:
            if x % i == 0:
                return False
            i += 2
        return True

    while not is_prime(n) or n in taken:
        n += 1
    taken.add(n)
    return n


def engram_moduli(config: NSConfig) -> List[List[List[int]]]:
    """每個 Engram 層 × 每個 n-gram 階數 × 每個 hash head 的質數模數（全模型不重複）。"""
    taken: set = set()
    out = []
    for _ in config.engram_layers:
        per_layer = []
        for _ in config.engram_orders:
            per_layer.append([_next_prime(config.engram_table_size, taken) for _ in range(config.engram_heads_per_order)])
        out.append(per_layer)
    return out
