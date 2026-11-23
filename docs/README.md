# 文件

## 架構設計
| 文件 | 內容 |
|---|---|
| [architecture.md](architecture/architecture.md) | NS 架構的每個元件、採用與不採用的依據、參數與速度的計算 |
| [tokenizer_and_template.md](architecture/tokenizer_and_template.md) | 32k byte-level BPE 的設計與驗收、特殊 token、對話模板 |
| [quantization_and_inference.md](architecture/quantization_and_inference.md) | int8 量化、ONNX 匯出、KV 緩衝、RK3399 上的推理 |
| [memory_system.md](architecture/memory_system.md) | 使用者記憶庫：檔案卡、筆記、帳本 |
| [context_tool_engine.md](architecture/context_tool_engine.md) | 上下文與工具引擎：分段、受限解碼、工具分級 |
| [character_card_spec.md](architecture/character_card_spec.md) | 角色卡撰寫規格（[JSON Schema](architecture/nslm-card-v2.schema.json)） |
| [papers_reading_list.md](architecture/papers_reading_list.md) | 架構參考的論文 |

## 實驗結果
| 文件 | 內容 |
|---|---|
| [archbench.md](experiments/archbench.md) | 小模型架構的受控比較（同資料、同參數量）：注意力變體、優化器、長上下文與開發板解碼 |
| [g2_ablation.md](experiments/g2_ablation.md) | 元件消融：QK-Norm、注意力閘門、value residual、Canon、Engram 等 |
| [tokenizer_bench.md](experiments/tokenizer_bench.md) | tokenizer 候選比較（詞表大小、三語壓縮率） |
| [param_calc.md](experiments/param_calc.md) | 各種尺寸的參數量、記憶體與速度估算 |
| [local_global_onnx.md](experiments/local_global_onnx.md) | 局部:全域注意力的 ONNX 匯出、正確性核對與解碼速度 |
| [ns_onnx_bench.md](experiments/ns_onnx_bench.md) | ONNX Runtime 推理量測 |
| [rk3399_board.md](experiments/rk3399_board.md)、[rk3399_components.md](experiments/rk3399_components.md) | RK3399 開發板實機：整體速度、記憶體、逐元件的解碼成本 |

這些文件是研發過程的紀錄，章節編號沿用原本的計畫；提到但沒有收錄的章節不在這個倉庫。
