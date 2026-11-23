# 第 3 章　技術證據表與架構取捨總表／第 4 章　規模、參數量與敏感度

> 標記同第 2 章。

## 3.0（第二版修訂）主線改為 NS 架構（長門櫻架構，NS-Arch v1）

你在第二輪回覆中決定：RK3399 用 **ONNX**（不用 GGUF），且架構**不要照抄現成模型**。這兩點改變了主線：
- 第一版選「Qwen3 相容」的主因是能直接用 llama.cpp 跑；改用 ONNX 後，任何由標準運算組成的 PyTorch 圖都能匯出，**自訂架構不再有部署代價**。
- 第一版的 Qwen3 相容 dense 模型**保留為對照組**（`NSConfig.plain_baseline()`）：每個新元件都要贏過它才留下。本章 3.1–3.4 與第 4 章仍是對照組與部署的分析基礎。

### 設計原則：把 RK3399 多出來的 RAM 換成「查表容量」

RK3399 的 decode 受記憶體頻寬限制（每個 token 要讀完所有 dense 權重），但我們的模型只用掉 500 MiB 預算的一半左右。NS 架構因此：
1. **dense 路徑保持小**（每個 token 都要讀的參數 ≈ M180），速度與 prefill 不變差。
2. **多出的 RAM 拿去放查表式記憶**（N-gram 雜湊表）：每個 token 只讀幾列，容量增加、頻寬幾乎不增加。
3. **只加有小模型證據、成本近零的元件**，每一項都能在 config 關掉並做消融。

### 元件（`src/nslm/modeling/`，已實作並測試）

| 元件 | 做法 | 來源 | 證據規模 | NS-M 成本 | ONNX／ARM | 標記 |
|---|---|---|---|---|---|---|
| 深窄 GQA 骨幹 | 24 層、d=768、H/Hkv=12/4、SwiGLU F=2048、tied embedding、RMSNorm | MobileLLM（2402.14905） | 125M／350M 消融 | 基準 | 標準運算 | 【實證】 |
| QK-Norm | q、k 每個 head 做 RMSNorm | OLMo 2（2501.00656）、Qwen3 | 0.6B 以上 | 近零 | 標準 | 【實證】 |
| **head-wise 輸出閘門** | SDPA 輸出乘上 sigmoid(xW_g)，每個 head 一個純量 | Gated Attention（Qwen，2505.06708，NeurIPS 2025） | 1.7B dense／15B MoE、3.5T token；MoE 表：PPL 6.026→5.792，只加 1.6M 參數（elementwise 5.761 但加 201M） | +0.22M 參數 | Sigmoid＋Mul | 【實證】大模型；小模型【待實測】 |
| **value residual** | 第 l 層 V = λ₁·V_l + λ₂·V_1 | ResFormer（2410.17897）；modded-nanogpt speedrun | 124M 級 | 近零 | 標準 | 【實證】小模型 |
| **partial RoPE＋NoPE 層** | 只旋轉 50% head 維度；每 4 層一層不用位置編碼 | GPT-NeoX；RNoPE（2501.18795）；SmolLM3 每 4 層一層 NoPE；Qwen3.5 partial 0.25 | 3B 級 | 0 | 標準 | 【實證】主要益處在長上下文 |
| **Canon 層（A、C）** | attention 前與 MLP 前各一個殘差式因果 depthwise 卷積（k=4） | Physics of LMs Part 4.1（2512.17351，NeurIPS 2025） | 合成任務＋學術規模真實預訓練；稱推理深度約 2 倍 | +0.15M 參數；狀態每點 3×d | 位移相加，標準運算 | 【實證】合成任務；真實小模型【待實測】 |
| **NS 記憶（Engram 式 N-gram 查表）** | 第 1、12 層：2/3-gram × 2 個雜湊 head，質數大小表（約 131k 列 × 64 維，共 67M 參數），以 hidden state 做 sigmoid(signed-sqrt) 閘門，後接 dilated 短卷積 | Engram（DeepSeek，2601.07372，2026-01）；Over-Tokenized Transformer（2501.16975） | Engram 在 27B MoE 上同參數、同算力勝過 MoE 基準；小模型【待查證】 | +67M **查表**參數（4-bit 約 36 MiB），每 token 只讀約 8 列 | Gather（可量化成 GatherBlockQuantized）＋int64 Mul/Add/Mod | 【實證】大模型；**本案核心賭注**【待實測】 |

和 Engram 原作的差異：雜湊由 XOR 改成多項式（Σ token×乘數 mod 質數），原因是 PyTorch 舊版 ONNX 匯出器不支援 XOR；沒有使用 token 正規化壓縮與 hyper-connection；規模縮小到每階 2 個 head。

### 已驗證（2026-11-08，`tests/test_modeling_ns.py`、`tests/test_onnx_export.py`）

- 6 種元件組合的「分段 prefill＋逐 token decode」與整段 forward 一致（< 1e-4）。
- 文件隔離打包：兩篇文件打包在同一列，attention、Canon、Engram 都不會跨文件（輸出與單獨計算一致）。
- HF：`AutoModelForCausalLM` 存取、tied embedding、`generate`（與手寫 greedy 結果相同）、梯度全部有限。
- ONNX：prefill 與 decode 的 ORT 輸出與 PyTorch 相同（< 1e-4，實測約 2e-7）。

### 尺寸

| 名稱 | 用途 | 總參數 | 每 token 讀取的 dense 參數 | 查表參數 | RK3399 估計（4-bit dense＋4-bit 查表＋fp32 KV 2048＋runtime） |
|---|---|---|---|---|---|
| NS-S | PoC | 123.5M | 89.9M | 33.6M | 約 163 MiB |
| **NS-M** | **主線** | **244.5M** | **177.4M** | **67.1M** | **約 281 MiB** |
| NS-M-big-mem | 記憶容量實驗 | 379.1M | 177.8M | 201.4M（三層） | 約 353 MiB |

（dense MiB 已計入 ONNX 匯出 tied embedding 時 LM head 會有兩份 4-bit 權重；KV 以 fp32 計，因為 ORT 在 ARMv8.0 上沒有 fp16 算術。）

### 消融計畫與去留規則（G2）

在 NS-S、相同 1B token、相同資料順序下跑：A0 對照組 → A1＋QK-Norm＋閘門 → A2＋value residual → A3＋partial RoPE／NoPE → A4＋Canon → A5＋NS 記憶 → A6 全部；最後對 A6 做 leave-one-out。先用 0.3B token 篩選（3070 每組約 4–5 h），前段班再跑 1B 確認（每組約 17 h，或 Colab A100 約 3–4 h）。

> **實作與澄清（2026-11-08）**：`scripts/eval/g2_ablation.py`。原文的 A1–A5 若逐步累加，A5 就等於全部、與 A6 重複，所以改成明確的三組：
>
> | 組 | 內容 |
> |---|---|
> | A0 | 對照組 `plain_baseline()`。**保留 QK-Norm**：Qwen3 類對照組本來就有，所以 A1 只測閘門 |
> | A1–A5 | A0 只加一個元件：閘門、value residual、partial RoPE＋NoPE、Canon A/C、Engram 記憶 |
> | A6 | 全部元件（= `configs/model/ns-s.yaml`） |
> | L-gate、L-vres、L-rope、L-canon、L-engram | A6 拿掉一個元件 |
>
> 執行方式：
> - 每組在獨立子程序訓練，資料順序相同（資料 seed 固定），模型 seed 由 `--seeds` 指定。
> - 已完成的組會跳過，中斷的組會續訓。
> - 報告寫在 `docs/experiments/g2_ablation.md`，內容是每來源 bpb、Δ 對 A0、tok/s、GPU 記憶體。
>
> 先跑篩選組 `python scripts/eval/g2_ablation.py`（A0–A6，7 組 × 0.3B，每次 2 列）。加速後在 3070 上實測：A0 約 4.7 h、A6 約 5.7 h，合計約 1.5 天。T4 的 Colab 版跑 A6＋L-*。

**保留條件**（兩項都要成立）：
1. 中文 holdout bpb 改善 ≥ 0.5%（兩個 seed 都成立），或在 120 組測試的子集上有明確改善。
2. 用隨機權重的 ONNX 在 RK3399 實測，該元件使 decode 變慢 ≤ 5%。

**整體門檻**：A6 必須比 A0 好 ≥ 2% bpb，否則主線退回對照組加上個別勝出的元件。**堆疊多個技巧可能互相抵銷，這是消融必須做的原因。**

### 仍不採用

MoE、MLA、MTP、BitNet、block 權重共享（理由見 3.1–3.4）；hyper-connections／mHC（證據在 ≥ 1B，殘差流寬度 ×4，先不做）；Differential Attention（QK 計算加倍，證據在 3B 以上）；Gated DeltaNet 混合（ONNX 的 chunked prefill 實作複雜，且我們的 context 短，延後到 G5）。

## 3.1 技術證據表

| 技術 | 來源與版本 | 小模型（≤ 1B）實證 | ARM 後端（llama.cpp） | 訓練成本 | 品質／速度／記憶體 | 採用 | 理由 |
|---|---|---|---|---|---|---|---|
| Dense decoder-only Transformer | Vaswani 2017（1706.03762）；Llama／Qwen3 系列 | 大量（SmolLM2、MobileLLM、Qwen3-0.6B） | 成熟（llama、qwen3 arch） | 基準 | 基準 | **主線** | 生態與工具鏈最完整，HF 與 GGUF 都免自訂程式碼 |
| GQA／MQA | GQA：Ainslie 2023（EMNLP，2305.13245）；MQA：Shazeer 2019（1911.02150） | MobileLLM 用 GQA；Qwen3-0.6B 16/8 | 原生 | 無額外 | KV 縮小 H/Hkv 倍；MQA 品質略降 | **採用 GQA**（H/Hkv = 3–4） | ≤2k context 時 KV 已小，GQA 主要省 decode 讀取量；MQA 收益不足以抵銷品質風險 |
| RMSNorm（pre-norm） | Zhang & Sennrich 2019（1910.07467） | 業界標準 | 原生 | 略省 | 穩定 | **採用** | — |
| RoPE | Su 2021（2104.09864） | 業界標準 | 原生，支援 context shift | 無 | θ 決定外推 | **採用**，θ = 1e5 | 2k–4k context 足夠；llama.cpp 可做 K-shift，不必整段重算 |
| SwiGLU | Shazeer 2020（2002.05202） | 業界標準 | 原生 | FFN 三個矩陣 | 同參數下品質較好 | **採用**，F ≈ 2.67–3×d | — |
| QK-Norm | Dehghani 2023（ViT-22B，2302.05442）；OLMo 2（2501.00656）；Qwen3（2505.09388） | Qwen3-0.6B 採用；可承受較高學習率 | 原生（qwen3 arch 的 q_norm/k_norm） | 可忽略 | 穩定性↑，速度不變 | **採用** | 成本近零，且可直接映射到 HF `Qwen3ForCausalLM` |
| Tied embeddings | Press & Wolf 2017（1608.05859）；MobileLLM | MobileLLM：125M 省約 16M 參數、精度損失很小 | 原生（無 output.weight 時用 token_embd） | 無 | 參數↓；**decode 時 LM head 仍要整個讀** | **採用** | 節省 RAM 與訓練顯存；注意它不減少每 token 讀取量 |
| 深而窄 | MobileLLM（2402.14905） | 125M/350M 消融：深窄優於寬淺 | 層數多 → 每 token 的 op 數多，略增排程開銷 | MFU 略降 | 同參數品質↑ | **採用**，G2 做深／寬對照 | 有直接的小模型證據 |
| Block 權重共享（MobileLLM-LS、ALBERT 1909.11942） | MobileLLM-LS | +0.x% 精度、參數不變但計算加倍 | **不支援**（需改 graph 或重複存 tensor） | 計算加倍 | RAM↓；RK3399 decode 讀取量**不減**（權重遠大於 1 MB L2） | 不採用 | 我們的 RAM 不是瓶頸；速度沒好處、相容性差 |
| Gated DeltaNet 混合（3:1） | Yang 2024（ICLR 2025，2412.06464）；Qwen3.5 小模型採 18 GDN + 6 gated attention（本次讀取官方 config） | Qwen3.5-0.8B 存在，但「同資料同算力 vs dense」的小規模公開消融有限 | llama.cpp 有 `qwen35`（README 範例即 Qwen3.5-0.8B-GGUF）；ARMv8.0 上 chunked delta-rule 速度【待實測】 | 需 fla Triton kernel（Windows 原生不便） | KV 只剩 1/4；固定 state 約 7 MB；狀態無法任意截斷 | **實驗線 X2** | 長上下文的唯一槓桿；但 ≤2k 時效益小，見 3.3 |
| Mamba／Mamba-2 | Gu & Dao 2023（2312.00752）；Dao & Gu 2024（2405.21060） | 130M–370M 有公開模型 | 有 mamba/mamba2 arch（第三方鏡像確認名稱）【中】 | 需專用 kernel | 回憶（recall）型任務弱於 attention | 不採用（純 SSM） | 陪聊需要精確引用前文（暱稱、更正），純 SSM 風險高 |
| RWKV-7 | Peng 2025（2503.14456） | 0.1B–2.9B 公開，多語 | 有 rwkv7 arch【中】 | 需專用 kernel | 同上 | 不採用 | 同上；且無法做 KV 式截斷與回滾 |
| Short-conv 混合（LFM2） | Liquid 2025（2511.23404） | LFM2-350M | 有 lfm2 arch【中】 | 一般 | 為裝置延遲搜尋；conv block 參數比 GQA 多 | 不採用（參考） | ≤2k context 時 attention 本來就便宜，看不出在 RK3399 的優勢 |
| 滑動視窗 | Longformer（2004.05150）、Mistral（2310.06825）、Gemma 2/3 local-global | Gemma-3-270M | 原生 | 無 | 長上下文 KV↓ | 不採用 | context ≤ 2k，收益近零 |
| MLA | DeepSeek-V2（2405.04434） | 缺小模型證據 | deepseek2 arch | 中 | KV 再壓縮 | 不採用 | KV 不是瓶頸，增加複雜度 |
| MoE | Switch（2101.03961）、Mixtral（2401.04088）、OLMoE（2409.02060） | 小規模（< 200M active）＋少量 token 的證據薄弱 | 原生（qwen3moe 等） | **所有專家都要 optimizer state** | decode 只讀 active 專家；RAM ∝ 總參數 | 不採用（見 3.2） | 決定性限制是 3070 顯存與資料量，不是 RK3399 RAM |
| MTP／投機解碼 | Gloeckle 2024（2404.19737）；DeepSeek-V3（2412.19437）；Leviathan 2023（2211.17192） | Gloeckle：MTP 在小模型反而變差 | 投機解碼需 draft 模型 | +10–20% | RK3399 驗證 k 個 token 需 k 倍算力 | 不採用（邊緣）；桌機另議 | 見 3.4 的計算 |
| 低位元訓練（FP8、BitNet b1.58） | Micikevicius 2022（2209.05433）；BitNet（2402.17764、2504.12285） | BitNet 證據在 2B／4T token；小規模品質落差大 | TQ1_0/TQ2_0 存在；ARMv8.0 效能【待實測】 | 3070 不支援 FP8 | — | 不採用 | 硬體不支援、資料量不足；改用 QAT（X1） |
| Muon optimizer | Jordan 2024（modded-nanogpt）；Moonlight（2502.16982） | 124M speedrun 約省 1/3 token | 與推論無關 | 略高（Newton-Schulz） | 同 token 下 loss 更低 | **G2 A/B** | `torch.optim.Muon` 已在你的 torch 2.14.1（本機確認） |
| WSD 學習率 | MiniCPM（2404.06395）；Hägele 2024（2405.18392） | MiniCPM 1–2B | — | 無 | 可隨時停在任一點做 decay 分支 | **採用** | 適合算力不確定的獨立開發 |

## 3.2 MoE 判斷依據

| 面向 | 對本案的計算 | 結論 |
|---|---|---|
| RK3399 RAM | 例：總參數 600M／active 150M，Q4 約 340 MiB → 放得進 640 MiB | 不是阻礙 |
| RK3399 decode | 只讀 active 專家 → 速度約等於 150M dense | 有利 |
| RK3399 prefill | 一個 ubatch 內不同 token 走不同專家，實際讀取接近全部專家 | 不利 |
| 3070 訓練 | 600M 總參數的 AdamW 狀態 ≈ 9.6 GB，**放不下 8 GB** | **阻礙** |
| 資料量 | 每個專家只看到部分 token；我們只有約 3–15B token 可用 | **阻礙** |
| 證據 | ≤ 200M active 的 MoE 在少量資料下勝過 dense 的公開證據很少 | 不確定 |

**結論**：不採用。在「資料 ≥ 50B token 且租用 ≥ 24 GB GPU」時，作為桌機路線重新評估。

## 3.3 為什麼 Gated DeltaNet 只當實驗線

- M180 在 2048 context 的 KV（Q8_0）只有 **25.5 MiB**，4096 也只有 51 MiB（param_calc C 表）。混合架構省下的 KV 對 700 MiB 預算影響很小。
- 混合架構的 recurrent state **無法局部截斷**：使用者「重新生成」或歷史滑窗時，只能從快照重算；dense 的 KV 可以直接截斷，llama.cpp 也能 K-shift。
- 在 RK3399 上，長上下文本身就不實用：4k token 的冷 prefill 在 M180 要 1–3 分鐘。
- 保留它的理由：若 G2 顯示同 token 下品質不輸 dense，且 llama.cpp ARM 速度不差，它是未來 8k+ 長對話的唯一可行架構。

## 3.4 投機解碼為何在 RK3399 不划算（計算）

一次驗證 k+1 個 token 的算力 ≈ (k+1)×0.35 GFLOP（M180 含 LM head），在 10 GFLOPS 下需 (k+1)×35 ms；權重只讀一次（約 200 MB、3.5 GB/s 下 57 ms）。k=4 時算力 175 ms 遠大於頻寬 57 ms，驗證本身就變成算力瓶頸。接受率 α=0.6 時，每次驗證平均產出 (1−α^(k+1))/(1−α) ≈ 2.3 token；再加上 draft 模型（例如 S60）產生 4 個 token 約 60–80 ms，合計約 **9–13 tok/s，不比原本的 11–15 tok/s 快**，還要多一個 draft 模型的 RAM 與工程。**不採用**；桌機 GPU 的頻寬／算力比不同，可另評估。

---

# 第 4 章　規模、參數量、記憶體與敏感度

## 4.1 參數計算式（每層、無 bias）

```
embedding      = V·d
attention(GQA) = d·H·hd（q；有 output gate 時 ×2）+ 2·d·Hkv·hd（k,v）+ H·hd·d（o）+ 2·hd（QK-Norm）
GDN(Qwen3.5)   = d·(2·Hk·dk + 2·Hv·dv)（q,k,v,z）+ d·2·Hv（β,α）+ (2·Hk·dk + Hv·dv)·k_conv + 2·Hv + dv + Hv·dv·d
SwiGLU FFN     = 3·d·F
norms          = 2·d（每層）+ d（final）
lm_head        = 0（tied）或 V·d
```

驗證程式：`scripts/eval/param_calc.py --verify` 以 transformers 5.19.0 的 `LlamaForCausalLM`、`Qwen3ForCausalLM`、`Qwen3_5ForCausalLM` 在 meta device 實例化同構模型逐組比對。**14 組設定（含 Qwen3.5 混合架構）的公式值與 HF 實作完全相同（差 0）**，輸出在 `docs/experiments/param_calc.md` B 表。

## 4.2 候選規模表（V = 32,768，tied embedding）

| 名稱 | 用途 | L | d | FFN | H / Hkv / hd | context | 混合 layout | 總參數 | embedding（佔比） | attention | FFN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NS2-50M | 現行對照（無 QK-Norm） | 12 | 512 | 1408 | 8/2/64 | 4096 | — | 50.6M | 16.8M（33%） | 7.9M | 26.0M |
| **S60** | 嚴格備援 | 16 | 512 | 1536 | 8/2/64 | 2048 | — | 65.0M | 16.8M（26%） | 10.5M | 37.8M |
| **S90-deep** | 小組主候選、PoC | 24 | 512 | 1536 | 8/2/64 | 2048 | — | 89.2M | 16.8M（19%） | 15.7M | 56.6M |
| S90-wide | 深／寬對照 | 16 | 640 | 1792 | 10/2/64 | 2048 | — | 91.8M | 21.0M（23%） | 15.7M | 55.1M |
| **M180** | **中組主線（推薦）** | 24 | 768 | 2048 | 12/4/64 | 2048（可延到 4096） | — | 176.2M | 25.2M（14%） | 37.8M | 113.3M |
| M250-deep | X1 容量對照 | 36 | 768 | 2048 | 12/4/64 | 2048 | — | 251.7M | 25.2M（10%） | 56.6M | 169.9M |
| M260-wide | X1 容量對照 | 20 | 1024 | 2816 | 16/4/64 | 2048 | — | 259.0M | 33.6M（13%） | 52.4M | 173.0M |
| M180-GDN3:1-eq | X2 混合（等參數） | 24 | 768 | 1792 | 12/4/64（attn）；GDN 6/6 heads×128 | 2048–8192 | 每 4 層 1 層 gated GQA，其餘 GDN | 190.7M | 25.2M（13%） | 13.0M | 99.1M（GDN 53.4M） |

選擇維度時的硬性規則：
- d、H·hd、F 取 **256 的倍數**（d=640 例外，只作對照），llama.cpp K-quant（Q4_K、Q6_K）的 block 是 256，不整除時會退回其他格式。
- hd = 64（小模型常見）；H/Hkv = 3–4。
- 層數 ≥ 24（深窄）。

### 「架構可調」不等於「權重可改大小」
同一份 config 能產生任何規模的**新模型**，但訓練好的權重固定在該形狀。要從 M180 得到 S90，只能重新訓練、做剪枝＋蒸餾（Minitron 類方法），或從大模型做 logit 蒸餾；要放大則需 depth/width growth 再繼續訓練。每一條都是額外的訓練成本，所以家族內每個規模都要**單獨訓練**，共用的只有程式碼、tokenizer、資料管線與評測。

## 4.3 記憶體試算（batch = 1，詳見 `docs/experiments/param_calc.md` C、D 表）

**KV 公式**：`KV bytes = batch × cached_tokens × L_attn × Hkv × hd × (K_bytes + V_bytes)`。
假設：K、V 同格式；Q8_0 每 32 個值帶一個 fp16 scale（1.0625 B/值），Q4_0 為 0.5625 B/值；llama.cpp 以 n_ctx 一次配置整塊（不是隨用隨長），所以佔用以 **n_ctx** 計，不是以實際 token 數計。

| 模型 | KV/token（F16） | 512 | 1024 | 2048 | 4096 | 4096 @Q8_0 | GDN state |
|---|---|---|---|---|---|---|---|
| S90-deep | 12 KiB | 6 MiB | 12 | 24 | 48 | 25.5 | — |
| M180 | 24 KiB | 12 | 24 | 48 | 96 | 51 | — |
| M260-wide | 20 KiB | 10 | 20 | 40 | 80 | 42.5 | — |
| M180-GDN3:1 | 6 KiB | 3 | 6 | 12 | 24 | 12.8 | 7.2 MiB（固定） |
| Qwen3-0.6B | 112 KiB | 56 | 112 | 224 | 448 | 238 | — |
| Qwen3.5-0.8B（text） | 12 KiB | 6 | 12 | 24 | 48 | 25.5 | 19.3 MiB |

**程序峰值 ≠ 參數量 × 位元數**。各階段峰值（M180 Q8_0、ctx 2048、llama.cpp）【估算，G2 實測】：

| 階段 | 主要佔用 | 估計峰值 | 說明 |
|---|---|---|---|
| 載入（mmap） | 權重以 file-backed page 出現 | 約 180 MiB RSS（隨讀取增加） | 不會先複製一份；`--no-mmap` 則為匿名記憶體 |
| 格式轉換（HF→GGUF→量化） | 在桌機做，不在板上 | 板上 0 | 量化在 RK3399 上做會同時佔用 F16 與輸出檔，**禁止在板上做** |
| prefill（ubatch 64） | 權重 + KV + compute buffer | 約 236 MiB | ubatch 越大 compute buffer 越大；不開 flash-attn 時加上 KQ 矩陣 ubatch×n_ctx×H×4 B |
| decode | 權重 + KV + 小 buffer | 約 230 MiB | 每 token 讀完整權重 |
| 切換 session | 若同時保留兩組 KV | +25.5 MiB／session | 建議單一 context 輪流使用，舊 session 以 state 檔存到 eMMC |
| 切換角色卡 | 前綴 cache 全部失效 | RAM 不變，延遲 +9–25 s | 見第 9 章 |

## 4.4 敏感度分析

| 變因 | 變化 | 對 RK3399 的影響（M180） | 對品質的影響 | 依據 |
|---|---|---|---|---|
| 詞表 16k→48k | 中文 1.79→2.06 字/token（+15%） | LM head 讀取 +8.4M 參數；**中文字/秒幾乎不變（21.8→21.9）** | 大詞表在小模型上稀有 token 學不好 | tokenizer_bench 實測＋換算 |
| 記憶體頻寬 2.5→5 GB/s | ×2 | decode 頻寬上限 12.5→24.9 tok/s | — | param_calc E 表 |
| 量化 Q8_0→Q4_0 | 每參數 1.06→0.56 B | 頻寬上限 +60%，但被算力上限（約 23 tok/s）截住 | 小模型 4-bit 退化較明顯 | 【待實測】 |
| context 1024→4096（已快取量） | KV 讀取 ×4 | 每 token 讀取 +20 MB（+10%） | 小模型長距離利用率有限 | 公式 |
| Hkv 4→2 | KV ÷2 | KV 25.5→12.8 MiB（2048） | 輕微下降 | GQA 論文 |
| 深 24→36 層（M250） | 參數 +43% | decode 11.3→7.9 tok/s（Q8） | 預期 bpb↓ | MobileLLM |
| 中文字/token ±10% | — | 中文字/秒 ±10% | — | 線性 |
