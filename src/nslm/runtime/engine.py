"""推論引擎：PyTorch（訓練出來的 checkpoint）與 ONNX Runtime（匯出的部署模型）共用同一個介面。

    eng = load_engine("models/ns-s-sft")      # 有 model.onnx 就用 ORT，否則用 PyTorch
    logits = eng.feed(prompt_ids)               # 分段 prefill；回傳最後一個位置的 logits（numpy float32 [vocab]）
    logits = eng.feed([next_id])                # decode
    eng.reset()                                 # 清空上下文

ORT 的兩種 KV 格式（見 nslm.modeling.onnx_export）：
- concat：每一步把整份 KV 當輸入、輸出新的一份（每步重新配置）。
- shared：固定長度的 KV 緩衝，用 IOBinding 同時綁成輸入與輸出，GroupQueryAttention 就地寫入，
  decode 時不再配置或複製快取。其他小狀態（Canon、Engram）用兩組預配置緩衝輪流當輸入與輸出。
  匯出裡有 decode.onnx 時，單 token 的步驟改用這張靜態圖（ORT 每步執行的節點少 2.5–4 倍），prefill 仍用 model.onnx。
- 局部:全域注意力（attn_window>0）：ns_export.json 裡形狀有 -1／-2 的才是會長大的全域 KV；局部層的 KV 固定
  [1,Hkv,W−1,hd]，和 Canon／Engram 一樣當小狀態（兩組緩衝輪流）。這種模型不能任意截斷（局部 KV 只有視窗內的位置），
  用快照還原。PyTorch 的兩個引擎局部層的 KV 仍整段保留（可以截斷），只是注意力套視窗。

GPU（CUDA）預設用 GraphTorchEngine：固定大小的 KV 緩衝＋單 token 解碼錄成 CUDA Graph。90M 的模型每步計算量很小，
逐層用 Python 下指令時 GPU 一直處在低時脈，同一段生成前段每秒十幾個 token、升頻後五十幾個（2026-11-14 實測）；
錄成一張圖之後每步只下一次指令，速度穩定而且快很多。不支援的模型（有 Canon／Engram 小狀態）退回 TorchEngine。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

EXPORT_META = "ns_export.json"


def _grows(s: Dict) -> bool:
    """ns_export.json 的狀態：形狀有 -1（concat）或 -2（shared）＝會隨上下文長大的全域 KV。"""
    return any(int(d) < 0 for d in s["shape"])


class ContextFull(RuntimeError):
    pass


class Engine:
    """子類別實作 `_reset()` 與 `_step(ids: np.ndarray[1,T]) -> logits [vocab]`。"""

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

    # ---------- 上下文管理：截斷、快照、還原（RTOS 的 context switch） ----------
    can_truncate: bool = False

    def truncate(self, pos: int) -> None:
        """把上下文截短到前 pos 個 token（回滾）。狀態只有 KV 的模型可以截到任意位置而且完全精確：
        KV 只讀到目前長度，後面的內容等於不存在。有 Canon／Engram 這類小狀態的模型做不到，要用快照還原。"""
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
        """目前上下文的完整狀態（複製一份）。之後 restore() 就回到這一刻，不用重新 prefill。"""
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
        np.savez(str(path), **self.snapshot())                # 不壓縮：KV 是浮點數，壓不小，載入要快

    def load_state(self, path) -> None:
        with np.load(str(path)) as z:
            self.restore({k: z[k] for k in z.files})

    def _get_state(self) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def _set_state(self, state: Dict[str, np.ndarray], pos: int) -> None:
        raise NotImplementedError


class TorchEngine(Engine):
    """PyTorch 推論：與 ONNX 匯出同一段程式（NSOnnxStep，concat KV），因此結果和部署模型一致。
    局部層（attn_window>0）的 KV 也整段保留（window_kv=False，注意力由 NSAttention 套帶狀遮罩），所以仍可以截斷。"""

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
    """CUDA 推論：每層一份固定長度（max_len）的 KV 緩衝，新 token 用 index_copy_ 就地寫入，attention 讀整個緩衝並用遮罩擋掉
    還沒寫的位置；單 token 解碼錄成 CUDA Graph，每步只要更新兩個輸入（token、位置）再重播。prefill 照常逐段執行。
    截斷只要改 pos（後面的位置本來就被遮住）。數值和 TorchEngine 一致（同一份權重、同一個 grouped_attention）。
    局部層（attn_window>0）：緩衝一樣是 max_len（可以截斷），遮罩多加「距離 < W」。不能交給 NSAttention 自己套視窗：
    它假設 query 在 KV 的最後 T 個位置，這裡的 KV 是整塊緩衝（2026-11-21 修正前局部層的結果是錯的）。"""

    def __init__(self, ckpt: Path, device: Optional[str] = None, prefill_chunk: int = 256, max_len: Optional[int] = None):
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
            layer.self_attn.manual = True                        # grouped_attention：吃 bool 遮罩、不複製 K/V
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
        self.graph = None
        self.s_logits = None
        self._capture()
        self.reset()

    def _forward(self, ids_t, pos_t):
        """ids_t [1,T]、pos_t [T]（都在 GPU 上）→ 最後一個位置的 logits [1,vocab]。"""
        from nslm.modeling.modeling_ns import grouped_attention
        mask = (self.kpos[None, :] <= pos_t[:, None])[None, None]          # [1,1,T,M]，True＝可看
        dist = pos_t[:, None] - self.kpos[None, :]
        local = {W: mask & (dist < W)[None, None] for W in set(self.windows.values())}
        scale = 1.0 / float(self.config.head_dim) ** 0.5

        def make_update(i):
            def upd(k, v):
                self.K[i].index_copy_(2, pos_t, k)
                self.V[i].index_copy_(2, pos_t, v)
                return self.K[i], self.V[i]
            return upd

        def make_local(i, W):                                              # 局部層：自己套「距離 < W」的遮罩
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

    def _capture(self) -> None:
        torch = self.torch
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), torch.no_grad():
                for _ in range(3):
                    self.s_logits = self._forward(self.s_ids, self.s_pos)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                self.s_logits = self._forward(self.s_ids, self.s_pos)
            self.graph = g
        except Exception:  # noqa: BLE001  錄不起來就用一般的逐步執行
            self.graph = None

    def _reset(self) -> None:
        pass                                                     # 緩衝不用清：pos 以後的位置都被遮罩擋掉

    def _step(self, ids: np.ndarray) -> np.ndarray:
        torch = self.torch
        T = ids.shape[1]
        with torch.no_grad():
            if T == 1 and self.graph is not None:
                self.s_ids.fill_(int(ids[0, 0]))
                self.s_pos.fill_(self.pos)
                self.graph.replay()
                out = self.s_logits
            else:
                ids_t = torch.from_numpy(np.ascontiguousarray(ids)).to(self.device)
                pos_t = torch.arange(self.pos, self.pos + T, device=self.device)
                out = self._forward(ids_t, pos_t)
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
        """spin：ORT 工作執行緒在節點之間忙等而不睡眠。RK3399 上 decode 快 11–13%（每步有兩千多個小節點，
        每次喚醒執行緒都要時間），代價是生成期間 CPU 會忙等；只在推論時發生，閒置時執行緒照樣睡眠。

        pretouch：啟動時就把整塊 KV 緩衝寫過一次，讓作業系統先配好實體記憶體。
        不這樣做的話，上下文每長一點就會在生成途中觸發缺頁（延遲抖動），常駐記憶體也會隨對話慢慢變大，
        看起來像記憶體洩漏。先配好之後，記憶體用量從啟動那一刻起就是定值（NS-Edge-S：2,048 token 約 50 MB）。

        decode_graph：匯出裡有 decode.onnx（單 token 靜態圖，見 nslm.modeling.onnx_export.NSDecodeStep）時，
        每次只餵一個 token 的步驟改用它，prefill 仍用 model.onnx；兩個 session 共用同一組 KV 與小狀態緩衝。
        靜態圖的 KV 緩衝長度是匯出時固定的（ns_export.json 的 decode.max_len），所以緩衝一律配置這個長度；
        要求的 max_len 比它大時不用 decode 圖。

        局部:全域注意力的匯出：只有形狀含 -2（-1）的全域 KV 配置 max_len 長的緩衝；局部層的 KV 固定 W−1 個位置，
        和 Canon／Engram 一起當小狀態（兩組緩衝輪流）。concat 圖有 total_len 輸入時也照樣餵。"""
        import onnxruntime as ort
        self.ort = ort
        self._preload_tables = int(preload_tables)             # 不超過這個大小的查表權重，啟動時先整張讀進來（0＝不讀）
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / EXPORT_META).read_text(encoding="utf-8"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.log_severity_level = 3                              # 只印錯誤：圖優化時「移除沒用到的常數」的警告有上百行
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
            dec = None                                         # 靜態圖的 KV 緩衝不夠長
        kv_len = self.max_len
        if dec:
            kv_len = int(dec["max_len"])
            self.max_len = min(int(max_len), kv_len) if max_len else kv_len
        self._shared_init = self._load_shared_initializers(model_dir) if dec else {}
        for name, ov in self._shared_init.items():             # 大型查表權重（embedding、Engram 表）兩個 session 共用一份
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
                        arr.fill(0.0)                          # 真的寫一次，實體記憶體現在就配好
                    self.kv_bufs[s["name"]] = (arr, ort.OrtValue.ortvalue_from_numpy(arr))
            self.small = [s for s in self.states_meta if not _grows(s)]     # 含局部層的 KV（固定 W−1 個位置）
            self.small_bufs = [{s["name"]: np.zeros(s["shape"], dtype=np.int64 if s["dtype"] == "int64" else np.float32)
                                for s in self.small} for _ in range(2)]
            self.small_ov = [{k: ort.OrtValue.ortvalue_from_numpy(v) for k, v in b.items()} for b in self.small_bufs]
        if self.dec_sess is not None:
            self._bind_decode()
        self.reset()

    def _load_shared_initializers(self, model_dir: Path) -> Dict:
        """ns_export.json 的 shared_initializers：model.onnx 與 decode.onnx 都有、只給 Gather 查表用的大型權重
        （embedding、Engram 表）。用唯讀 memmap 映射 model.onnx.data 裡的那一段，經 add_initializer 交給兩個 session：
        和 ORT 自己映射外部資料一樣只在查到時才載入，但兩個 session 查到的列只佔一份記憶體
        （不共用時各自映射不同的檔案，長時間生成後兩份都會逐漸載入）。不能用 np.fromfile：那會一次讀進整張表。"""
        out = {}
        self._shared_arrays = []                               # 映射要活得比 session 久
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
        """把整張映射讀一遍：之後查表不會再觸發從儲存裝置讀取（RK3399 的 SD 卡經過 ntfs-3g，
        第一次查到的 token 每列都要從卡片讀，長對話裡新詞越多 prefill 越慢）。仍是檔案映射：記憶體吃緊時系統可以回收。"""
        flat = arr.reshape(-1).view(np.uint8)
        acc = 0
        for s in range(0, flat.size, block):
            acc ^= int(flat[s:s + block:4096].sum())           # 每個分頁碰一次就夠
        del acc

    def _bind_decode(self) -> None:
        """decode 圖的 IOBinding 只綁一次：小狀態兩組緩衝輪流當輸入／輸出，所以預先建兩份（依目前是哪一組）。
        每步只改 input_ids／total_len 兩個 numpy 緩衝的內容，不再重新綁定。"""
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
            self.cur = 0                                       # 哪一組小狀態緩衝是目前的輸入
            for s in self.small:
                self.small_bufs[0][s["name"]][...] = self._fresh_small(s)
            return                                             # KV 緩衝不用清：GroupQueryAttention 只讀到 total_len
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
            io.bind_ortvalue_output(f"out.{name}", ov)        # 同一塊緩衝：就地更新
        for s in self.small:
            io.bind_ortvalue_input(f"in.{s['name']}", self.small_ov[a][s["name"]])
            io.bind_ortvalue_output(f"out.{s['name']}", self.small_ov[b][s["name"]])
        io.bind_ortvalue_output("logits", self._ov_logits)
        self.sess.run_with_iobinding(io)
        self.cur = b
        return self.logits[0].copy()


    @property
    def can_truncate(self) -> bool:
        return all(_grows(s) for s in self.states_meta)        # 只有會長大的 KV：截到任意位置都精確

    def _truncate(self, pos: int) -> None:
        if self.kv == "concat":
            for s in self.states_meta:
                if _grows(s):
                    self.states[s["name"]] = np.ascontiguousarray(self.states[s["name"]][:, :, :pos])
        # shared：KV 緩衝不用動，GroupQueryAttention 只讀到 total_len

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
    """path：ONNX 匯出資料夾、checkpoint 資料夾，或整個訓練輸出資料夾（自動挑 final 或最新的 checkpoint）。"""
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
            pass                                                 # 有小狀態的模型：用一般的 TorchEngine
    return TorchEngine(ckpt, device=device, max_len=max_len, prefill_chunk=prefill_chunk or 256)
