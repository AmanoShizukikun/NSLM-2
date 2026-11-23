# 自訓繁中小型 LLM：論文閱讀清單與 PDF 下載網址

整理日期：2026-11-08。年份以最初公開年份為主；會議版或修訂版可能較晚。

## 專案適用範圍

自隨機權重訓練、可調規模的繁中優先模型；RK3399／2GB 執行 Discord 文字服務；一般電腦執行 3D／語音客戶端。推理與角色動作輸出是兩項可獨立訓練、獨立啟閉的能力。

這是方法與工程參考清單，不是宣稱論文中的完整模型、程式碼或效能已在 RK3399 驗證。部分研究的語言、模型尺度與測試硬體不同，需另做繁中與板上實驗。PDF 使用原作者 arXiv 或正式會議來源，未鎖定版本的網址可能指向後續修訂版。

## 建議先讀順序

MobileLLM → SmolLM2 → GQA → KIVI → T-MAC → Qwen3 → Toolformer → XGrammar-2。

## 一、小模型架構與完整訓練方法

### 1. MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases（2024）

重點：深而窄的網路、embedding sharing、GQA，以及小於 1B 模型的架構消融。論文涵蓋 125M／350M 配置，接近本專案探索尺度。
適用：作為第一版 Transformer 基線及參數配置實驗的參考。權重共享不能直接解讀為等比例減少計算。
論文：https://arxiv.org/abs/2402.14905
PDF：https://arxiv.org/pdf/2402.14905
作者程式庫：https://github.com/facebookresearch/MobileLLM

### 2. SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model（2025）

重點：語料選擇、分階段資料混合、小規模消融與對話後訓練。
適用：規劃資料工程及預訓練／SFT，而不只設計網路。論文主要分析 1.7B 模型，不能把其結果或資料成本直接當成 135M／350M 繁中模型的保證。
論文：https://arxiv.org/abs/2502.02737
PDF：https://arxiv.org/pdf/2502.02737
作者程式庫：https://github.com/huggingface/smollm

### 3. MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies（2024）

重點：模型規模實驗、可縮放的訓練策略，以及 Warmup–Stable–Decay（WSD）學習率排程。
適用：建立可設定尺寸的模型家族，先用小實驗決定配置，再擴大投入。論文的模型尺度與總參數計法需核對，不能直接等同本案低記憶體候選。
論文：https://arxiv.org/abs/2404.06395
PDF：https://arxiv.org/pdf/2404.06395
作者程式庫：https://github.com/OpenBMB/MiniCPM

### 4. LFM2 Technical Report（2025）

重點：將裝置延遲與記憶體納入架構搜尋，採 gated short convolutions 與部分 GQA 的混合架構，並說明蒸餾及後訓練。
適用：作為 Transformer 基線之外的候選，特別參考「先量測硬體再選架構」的方法。報告的 CPU 加速不等於 RK3399 已能取得相同比例。
論文：https://arxiv.org/abs/2511.23404
PDF：https://arxiv.org/pdf/2511.23404
作者介紹：https://www.liquid.ai/research/lfm2-technical-report

## 二、記憶體、量化與 CPU 推論

### 5. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints（2023）

重點：用較少的 KV heads 在 MHA 與 MQA 間取得品質／推論效率折衷。
適用：第一版 attention 與 KV cache 設計；減少 cache 不代表壓縮所有模型權重。
論文：https://aclanthology.org/2023.emnlp-main.298/
PDF：https://aclanthology.org/2023.emnlp-main.298.pdf

### 6. AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration（2023）

重點：使用 activation 統計輔助低位元權重量化。
適用：研究 weight-only PTQ 與品質保留。方法、儲存格式與部署 kernel 必須分開驗證，不假設現成實作就能在 RK3399 加速。
論文：https://arxiv.org/abs/2306.00978
PDF：https://arxiv.org/pdf/2306.00978

### 7. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache（2024）

重點：分析 K／V 分布差異，分別採 per-channel 與 per-token 量化。
適用：直接對應 KV cache 量化需求。論文中的批次吞吐與記憶體改善不能直接外推到單會話 ARM CPU；亦不等於任意 recurrent state 都能套同一方法。
論文：https://arxiv.org/abs/2402.02750
PDF：https://arxiv.org/pdf/2402.02750
作者程式庫：https://github.com/jy-yuan/KIVI

### 8. T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge（2024；EuroSys 2025）

重點：以查找表實作低位元權重與較高精度 activation 的運算，減少反量化開銷。
適用：研究 CPU 上如何讓低位元模型真的快，而不只是檔案變小。論文其他 CPU 與 Raspberry Pi 5 的結果不能當成 RK3399 成績。
論文：https://arxiv.org/abs/2407.00088
PDF：https://arxiv.org/pdf/2407.00088
作者程式庫：https://github.com/microsoft/T-MAC

### 9. MobileLLM-Pro Technical Report（2025）

重點：4-bit quantization-aware training、自蒸餾、資料混合與 specialist model merging。
適用：在 PTQ 品質退化較大時，規劃 QAT 或自蒸餾實驗。論文約 1B 模型與長上下文不是本案必須照搬的配置。
論文：https://arxiv.org/abs/2511.06719
PDF：https://arxiv.org/pdf/2511.06719

## 三、資料、tokenizer 與後訓練

### 10. Training Compute-Optimal Large Language Models（Chinchilla，2022）

重點：固定訓練計算預算下，模型參數與資料量的配置。
適用：建立訓練成本估算。訓練 compute-optimal 與固定部署大小下追求最佳品質是不同目標，不把某個 token／參數比例當成永久通則。
論文：https://arxiv.org/abs/2203.15556
PDF：https://arxiv.org/pdf/2203.15556

### 11. SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing（2018）

重點：不依賴既有分詞的子詞 tokenizer／detokenizer 設計。
適用：繁中／英文／日文 tokenizer、詞表大小與文字正規化實驗；它是候選工具與方法，不是三語任務必然最優的結論。
論文：https://aclanthology.org/D18-2012/
PDF：https://aclanthology.org/D18-2012.pdf

### 12. FineWeb2: One Pipeline to Scale Them All — Adapting Pre-Training Data Processing to Every Language（2025）

重點：多語語料的語言辨識、過濾、去重與資料再平衡。
適用：參考中英日資料管線；台灣繁中、在地用語及合法性仍須另外檢驗，不能把全球多語資料直接視為台灣在地化資料集。
論文：https://arxiv.org/abs/2506.20920
PDF：https://arxiv.org/pdf/2506.20920
作者程式庫：https://github.com/huggingface/fineweb-2

### 13. Direct Preference Optimization: Your Language Model is Secretly a Reward Model（2023）

重點：以偏好配對直接調整語言模型，不另行訓練傳統 RLHF reward model 的方法。
適用：在模型已能聊天後，改善回答風格、角色一致與不必要的冗長；不是替代預訓練的方法，也不保證某個小模型必然改善。
論文：https://arxiv.org/abs/2305.18290
PDF：https://arxiv.org/pdf/2305.18290

## 四、推理選配、工具使用與獨立動作輸出

### 14. Qwen3 Technical Report（2025）

重點：同一模型的 thinking／non-thinking 模式、thinking budget 與強到弱蒸餾。
適用：推理開關的主要方法參考；不要把文中原始 Qwen3 的行為直接套到後續所有型號。模式控制不等於移除共用 backbone 的參數。
論文：https://arxiv.org/abs/2505.09388
PDF：https://arxiv.org/pdf/2505.09388
官方程式庫：https://github.com/QwenLM/Qwen3

### 15. MobileLLM-R1: Exploring the Limits of Sub-Billion Language Model Reasoners with Open Training Recipes（2025）

重點：小於 1B 的推理模型、公開的資料來源與混合／訓練流程。
適用：研究極小模型是否值得加入推理能力。官方說明其最終模型偏重數學、程式與科學，不是通用陪聊品質的直接證明；仍涉及兆級 token 的訓練。
論文：https://arxiv.org/abs/2509.24945
PDF：https://arxiv.org/pdf/2509.24945
作者程式庫：https://github.com/facebookresearch/MobileLLM-R1
官方模型說明：https://huggingface.co/facebook/MobileLLM-R1-360M-base

### 16. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning（2025）

重點：推理後訓練、強化學習、cold-start 與蒸餾。
適用：了解推理能力如何培養；R1-Zero 沒有先做 SFT，不代表從隨機權重直接用 RL 學到完整語言能力。不要把大型模型訓練成本原樣搬到第一版陪聊模型。
論文：https://arxiv.org/abs/2501.12948
PDF：https://arxiv.org/pdf/2501.12948

### 17. Toolformer: Language Models Can Teach Themselves to Use Tools（2023）

重點：學習何時呼叫 API、選哪個工具、提供哪些參數及使用回傳結果。
適用：可將 sit／wave／pick_up 設計成受控高階技能。這是本專案的設計延伸，不是原論文已完成 3D 動畫；也沒有自動提供本案四種開關組合。
論文：https://arxiv.org/abs/2302.04761
PDF：https://arxiv.org/pdf/2302.04761

### 18. XGrammar-2: Efficient Dynamic Structured Generation Engine for Agentic LLMs（2026）

重點：TagDispatch、動態結構切換與跨 grammar 快取。不同版本的標題字序可能不同，arXiv ID 為 2601.04426。
適用：台詞／推理／動作的結構化輸出與標籤切換。這是推論／格式約束方法，不會單獨教會模型正確動作，也不保證語意正確、授權有效或場景執行成功。
論文：https://arxiv.org/abs/2601.04426
PDF：https://arxiv.org/pdf/2601.04426
作者程式庫：https://github.com/mlc-ai/xgrammar

## 五、角色人格、記憶與桌機伴侶系統

### 19. Personalizing Dialogue Agents: I have a dog, do you have pets too?（PersonaChat，2018）

重點：以 persona 資料條件化對話及評估角色一致性。
適用：可修改角色卡、多角色訓練與一致性測試；其英文資料與早期模型不是台灣繁中陪聊的成品方案。
論文：https://aclanthology.org/P18-1205/
PDF：https://aclanthology.org/P18-1205.pdf

### 20. MemGPT: Towards LLMs as Operating Systems（2023）

重點：在有限上下文下管理不同層級的外部記憶與控制流程。
適用：Discord 跨次對話及桌機伴侶記憶。是應用層管理，不是 KV cache 量化，也不是把所有使用者資訊永久寫進模型權重；小模型的管理可靠性需另測。
論文：https://arxiv.org/abs/2310.08560
PDF：https://arxiv.org/pdf/2310.08560
作者專案：https://research.memgpt.ai/

### 21. Generative Agents: Interactive Simulacra of Human Behavior（2023）

重點：記憶、檢索、反思、規劃與虛擬環境中的角色行為。
適用：桌機端「角色會生活、做事」的系統參考；不是 3D 渲染或小模型網路架構論文。不建議第一版直接照搬頻繁呼叫 LLM 的完整多代理模擬。
論文：https://arxiv.org/abs/2304.03442
PDF：https://arxiv.org/pdf/2304.03442

## 六、進階架構實驗，不必全部納入第一版

### 22. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality（Mamba-2，2024）

重點：結構化狀態空間模型與 attention 的關係、Mamba-2 的架構及算法。
適用：探索以 recurrent state 降低長上下文狀態開銷；不能僅從 GPU 計算結果推論 ARM CPU 速度。
論文：https://arxiv.org/abs/2405.21060
PDF：https://arxiv.org/pdf/2405.21060

### 23. Gated Delta Networks: Improving Mamba2 with Delta Rule（2024；ICLR 2025）

重點：結合 gating 與 delta rule，並探索與 attention／Mamba-2 混合。
適用：研究 linear attention／hybrid 主幹。需要另測小規模品質、量化與後端成本，有限大小 state 不等於無限無損記憶。
論文：https://arxiv.org/abs/2412.06464
PDF：https://arxiv.org/pdf/2412.06464
作者程式庫：https://github.com/NVlabs/GatedDeltaNet

### 24. BitNet b1.58 2B4T Technical Report（2025）

重點：原生極低位元模型的訓練與部署，而不只是訓練後壓縮。
適用：從零訓練低位元模型的實驗線；不可解讀為任何普通模型都能無損轉成 1.58-bit。訓練仍使用高精度 master weights，整機 RAM 也不只三值權重。
論文：https://arxiv.org/abs/2504.12285
PDF：https://arxiv.org/pdf/2504.12285
官方推論程式庫：https://github.com/microsoft/BitNet

## 將論文對應到本專案的實驗

- 模型基線：用 MobileLLM 與 GQA 決定小型 Transformer 候選，與 LFM2／Gated DeltaNet 等作受控比較。
- 資料與訓練：用 SmolLM2、MiniCPM、FineWeb2、SentencePiece 規劃資料、詞表、排程及消融。
- 板上部署：分別驗證權重量化、KV 量化、kernel 與整個 Discord 服務記憶體；參考 AWQ、KIVI、T-MAC、MobileLLM-Pro。
- 選配通道：Qwen3 提供推理模式參考，Toolformer 提供高階動作／工具能力訓練參考，XGrammar-2 提供輸出結構約束參考。三者不是直接相加就完成產品，仍要設計資料、能力清單、四組模式測試、parser、驗證器與執行回報。
- 人格與記憶：PersonaChat、MemGPT、Generative Agents 提供不同應用層思路；不必把長期偏好、世界狀態及微動都塞進模型權重。

注意：閱讀與下載論文不等於取得程式碼、模型權重、資料或素材的任意使用授權；實作前分別核對各資產授權。
