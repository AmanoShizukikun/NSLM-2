# NS 架構 ONNX 基準（自動產生；x86 桌機，僅供相對比較，不是 RK3399 成績）

設定：d=512、24 層、H/Hkv=8/2、FFN 1536、V=32768；ns_full 另含 Engram（第 1、12 層，2/3-gram × 2 head，每表 65,536+ 列 × 64 維）、Canon A/C、headwise 閘門、value residual、partial RoPE＋NoPE。intra-op 執行緒 2；prefill 128 token；decode 64 token（concat 式 KV）。

| 變體 | 總參數 | 每 token 讀取的 dense 參數 | Engram 查表參數 |
|---|---|---|---|
| baseline | 89.2M | 89.2M | 0.0M |
| ns_full | 123.5M | 89.9M | 33.6M |

| 變體 | 格式 | 檔案大小 | session 常駐 RSS | 峰值 RSS | 載入秒數 | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|---|---|
| baseline | fp32 | 405 MiB | 432 MiB | 440 MiB | 1.5 | 1506 | 86.2 |
| baseline | q4 | 64 MiB | 68 MiB | 95 MiB | 1.3 | 1378 | 64.3 |
| baseline | int8 | 150 MiB | 117 MiB | 133 MiB | 1.3 | 3259 | 210.9 |
| ns_full | fp32 | 535 MiB | 572 MiB | 581 MiB | 3.5 | 1344 | 78.8 |
| ns_full | q4 | 85 MiB | 78 MiB | 114 MiB | 3.3 | 1205 | 59.2 |
| ns_full | int8 | 280 MiB | 129 MiB | 150 MiB | 3.2 | 2415 | 165.1 |
