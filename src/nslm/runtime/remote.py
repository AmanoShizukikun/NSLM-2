"""遠端引擎（2026-11-14）：模型放在別台機器（RK3399 開發板的 ONNX Runtime），WebUI 這邊照常做取樣、文法、記憶與防護。

用途：這台電腦的 GPU 被別的工作占用時，WebUI 改用開發板上的模型，不在 GPU 上再載一個。

    eng = RemoteEngine("192.168.0.10:7861", authkey=b"...")    # 介面和 Engine 一樣：reset／feed／truncate／snapshot

伺服端是 scripts/deploy/board_serve.py（只需要 numpy＋onnxruntime）。連線用 multiprocessing.connection（authkey 做 HMAC 驗證，
只在區網用）。協定：送 (指令, 參數…)，回 ("ok", 結果) 或 ("err", 訊息)。
- info → {max_len, prefill_chunk, can_truncate, model, vocab}
- reset／feed(ids) → logits（float32；試過 float16，greedy 會在很接近的候選之間選到不同的字）／truncate(pos)／snapshot → 快照編號／restore(編號) → pos

斷線重連時，這邊記得目前上下文的 token（hist），重新連上就把它們重送一次，所以呼叫端不會看到狀態不一致。
快照只留在伺服端（KV 很大，不搬過網路）；伺服端重開後快照沒了，就用快照裡記的 token 重算。
"""

from __future__ import annotations

import time
from multiprocessing.connection import Client
from typing import Dict, List, Optional, Sequence

import numpy as np

from .engine import ContextFull, Engine

DEFAULT_PORT = 7861


def parse_address(address: str):
    host, _, port = address.rpartition(":")
    return (host, int(port)) if host else (address, DEFAULT_PORT)


class RemoteError(RuntimeError):
    pass


class RemoteEngine(Engine):
    can_truncate = True                       # 伺服端不能截斷時，這邊用「重設＋重送」模擬

    def __init__(self, address: str, authkey: bytes, timeout: float = 180.0, retries: int = 2):
        self.address, self.authkey, self.timeout, self.retries = parse_address(address), authkey, float(timeout), int(retries)
        self.conn = None
        self.hist: List[int] = []             # 伺服端目前上下文裡的 token（重連時重送）
        self.pos = 0
        self.info = self._connect()
        self.max_len = int(self.info["max_len"])
        self.prefill_chunk = int(self.info.get("prefill_chunk") or 64)
        self.remote_truncate = bool(self.info.get("can_truncate"))
        self.model_name = str(self.info.get("model") or "")
        self.stats = {"reconnects": 0, "replayed_tokens": 0, "bytes_in": 0}

    # ---------------------------------------------------------------- 連線
    def _connect(self) -> Dict:
        self.close()
        self.conn = Client(self.address, authkey=self.authkey)
        return self._call_once("info")

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
        self.conn = None

    def __del__(self):  # noqa: D105
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def _call_once(self, *msg):
        self.conn.send(msg)
        if not self.conn.poll(self.timeout):
            raise TimeoutError(f"遠端引擎 {self.address} 超過 {self.timeout:.0f} 秒沒有回應")
        status, payload = self.conn.recv()
        if status != "ok":
            raise RemoteError(str(payload))
        return payload

    def _call(self, *msg):
        """斷線就重連、把 hist 重送一次再重試；伺服端回報的錯誤（RemoteError）不重試。"""
        last = None
        for attempt in range(self.retries + 1):
            try:
                if self.conn is None:
                    self._reconnect()
                return self._call_once(*msg)
            except RemoteError:
                raise
            except (OSError, EOFError, TimeoutError) as e:      # noqa: PERF203
                last = e
                self.close()
                time.sleep(min(2.0 * (attempt + 1), 5.0))
        raise ConnectionError(f"連不上遠端引擎 {self.address}：{last}")

    def _reconnect(self) -> None:
        self._connect()
        self.stats["reconnects"] += 1
        if self.hist:                                         # 新的伺服端是空的：把目前上下文重送一次
            self._call_once("reset")
            self._call_once("feed", list(self.hist))
            self.stats["replayed_tokens"] += len(self.hist)

    # ---------------------------------------------------------------- Engine 介面
    def _reset(self) -> None:
        self._call("reset")
        self.hist = []

    def feed(self, ids: Sequence[int]) -> np.ndarray:
        ids = [int(t) for t in np.asarray(ids, dtype=np.int64).reshape(-1)]
        if not ids:
            raise ValueError("feed 至少要一個 token")
        if self.pos + len(ids) > self.max_len:
            raise ContextFull(f"上下文已滿：{self.pos} + {len(ids)} > {self.max_len}")
        logits = self._call("feed", ids)                     # 一次送完，分段 prefill 在伺服端做
        self.hist.extend(ids)
        self.pos += len(ids)
        self.stats["bytes_in"] += int(getattr(logits, "nbytes", 0))
        return np.asarray(logits, dtype=np.float32)

    def _truncate(self, pos: int) -> None:
        keep = self.hist[:pos]
        if self.remote_truncate:
            self._call("truncate", int(pos))
        else:
            self._call("reset")
            if keep:
                self._call("feed", keep)
        self.hist = keep

    def snapshot(self) -> Dict[str, np.ndarray]:
        hid = self._call("snapshot")
        return {"__remote__": np.array([int(hid)], dtype=np.int64), "__tokens__": np.asarray(self.hist, dtype=np.int64),
                "__pos__": np.array([self.pos], dtype=np.int64)}

    def restore(self, snap: Dict[str, np.ndarray]) -> None:
        toks = [int(t) for t in np.asarray(snap.get("__tokens__", []), dtype=np.int64).reshape(-1)]
        pos = int(np.asarray(snap["__pos__"]).reshape(-1)[0])
        if pos > self.max_len:
            raise ContextFull(f"快照長度 {pos} 超過上下文上限 {self.max_len}")
        ok = False
        if "__remote__" in snap:
            try:
                ok = int(self._call("restore", int(np.asarray(snap["__remote__"]).reshape(-1)[0]))) == pos
            except RemoteError:                                 # 伺服端重開過、快照沒了：用 token 重算
                ok = False
        if not ok:
            if len(toks) != pos:
                raise ValueError("快照裡沒有遠端快照，也沒有完整的 token，無法還原")
            self._call("reset")
            if toks:
                self._call("feed", toks)
        self.hist, self.pos = toks, pos

    # save_state／load_state 沿用 Engine 的 np.savez：存的是快照編號＋token，不是 KV


# ----------------------------------------------------------------------------- HTTP 版（scripts/deploy/nslm_server.py）
class RemoteServerError(RuntimeError):
    """伺服器回了錯誤（status 與 error.type 在屬性裡）。"""

    def __init__(self, status: int, kind: str, msg: str):
        super().__init__(f"{status} {kind}: {msg}")
        self.status, self.kind = status, kind


def http_json(base_url: str, path: str, body: Optional[Dict] = None, api_key: Optional[str] = None, timeout: float = 15.0):
    """對 NSLM 伺服器（或任何 OpenAI 相容伺服器）送一個請求，回 (status, JSON 或 bytes)。WebUI 測試連線、抓模型清單用。"""
    import json as _json
    import urllib.error
    import urllib.request
    url = base_url.rstrip("/") + path
    data = None if body is None else _json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="GET" if body is None else "POST",
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            ctype = r.headers.get("Content-Type", "")
            return r.status, (_json.loads(raw.decode("utf-8")) if "json" in ctype else raw)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, _json.loads(raw.decode("utf-8"))
        except ValueError:
            return e.code, {"error": {"message": raw.decode("utf-8", "replace")[:200]}}


class HttpEngine(Engine):
    """用 NSLM 伺服器的 /nslm/engine/* 當引擎（WebUI 輸入伺服器網址就能用）。和 RemoteEngine 一樣記得 hist：
    session 不見（伺服器重開、換過模型、閒置太久）或斷線時，重開 session、把目前上下文重送一次。"""
    can_truncate = True

    def __init__(self, base_url: str, model: Optional[str] = None, api_key: Optional[str] = None, timeout: float = 180.0,
                 retries: int = 2):
        from urllib.parse import urlsplit
        u = urlsplit(base_url if "://" in base_url else "http://" + base_url)
        if u.scheme not in ("http", "https"):
            raise ValueError(f"不支援的網址：{base_url}")
        self.base_url, self.scheme, self.host, self.prefix = base_url.rstrip("/"), u.scheme, u.netloc, u.path.rstrip("/")
        self.model, self.api_key, self.timeout, self.retries = model, api_key, float(timeout), int(retries)
        self.conn = None
        self.session: Optional[str] = None
        self.hist: List[int] = []
        self.pos = 0
        self.stats = {"reconnects": 0, "replayed_tokens": 0, "bytes_in": 0}
        info = self._open()
        self.max_len = int(info["max_len"])
        self.prefill_chunk = int(info.get("prefill_chunk") or 64)
        self.model_name = str(info.get("model") or model or "")

    # ---------------------------------------------------------------- HTTP（keep-alive，一條連線重複用）
    def _http(self, path: str, body: Dict):
        import http.client
        import json as _json
        if self.conn is None:
            cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
            self.conn = cls(self.host, timeout=self.timeout)
        data = _json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        self.conn.request("POST", self.prefix + path, body=data, headers=headers)
        r = self.conn.getresponse()
        raw = r.read()
        if r.status != 200:
            try:
                err = _json.loads(raw.decode("utf-8")).get("error") or {}
            except ValueError:
                err = {"message": raw[:200].decode("utf-8", "replace")}
            raise RemoteServerError(r.status, str(err.get("type") or ""), str(err.get("message") or ""))
        if r.getheader("Content-Type", "").startswith("application/octet-stream"):
            return raw
        return _json.loads(raw.decode("utf-8"))

    def close(self) -> None:
        if self.session and self.conn is not None:
            try:
                self._http("/nslm/engine/close", {"session": self.session})
            except Exception:  # noqa: BLE001
                pass
        self.session = None
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
        self.conn = None

    def __del__(self):  # noqa: D105
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def _open(self) -> Dict:
        info = self._http("/nslm/engine/open", {"model": self.model} if self.model else {})
        self.session = info["session"]
        return info

    def _call(self, op: str, **kw):
        last = None
        for attempt in range(self.retries + 1):
            try:
                if self.session is None:
                    self._reopen()
                return self._http(f"/nslm/engine/{op}", {"session": self.session, **kw})
            except RemoteServerError as e:
                if e.kind != "session_not_found":
                    raise
                last = e
                self.session = None                          # 伺服器那邊的 KV 不在了：重開並重送
            except (OSError, TimeoutError) as e:   # noqa: PERF203  連線斷了：重連（session 可能還在）
                last = e
                if self.conn is not None:
                    try:
                        self.conn.close()
                    except OSError:
                        pass
                self.conn = None
                time.sleep(min(1.0 * (attempt + 1), 3.0))
        raise ConnectionError(f"遠端伺服器 {self.base_url} 沒有回應：{last}")

    def _reopen(self) -> None:
        self._open()
        self.stats["reconnects"] += 1
        if self.hist:
            self._http("/nslm/engine/feed", {"session": self.session, "ids": list(self.hist)})
            self.stats["replayed_tokens"] += len(self.hist)

    # ---------------------------------------------------------------- Engine 介面
    def _reset(self) -> None:
        self._call("reset")
        self.hist = []

    def feed(self, ids: Sequence[int]) -> np.ndarray:
        ids = [int(t) for t in np.asarray(ids, dtype=np.int64).reshape(-1)]
        if not ids:
            raise ValueError("feed 至少要一個 token")
        if self.pos + len(ids) > self.max_len:
            raise ContextFull(f"上下文已滿：{self.pos} + {len(ids)} > {self.max_len}")
        raw = self._call("feed", ids=ids)
        self.hist.extend(ids)
        self.pos += len(ids)
        self.stats["bytes_in"] += len(raw)
        return np.frombuffer(raw, dtype=np.float32).copy()

    def _truncate(self, pos: int) -> None:
        self._call("truncate", pos=int(pos))
        self.hist = self.hist[:pos]

    def snapshot(self) -> Dict[str, np.ndarray]:
        h = self._call("snapshot")["handle"]
        return {"__remote__": np.array([int(h)], dtype=np.int64), "__tokens__": np.asarray(self.hist, dtype=np.int64),
                "__pos__": np.array([self.pos], dtype=np.int64)}

    def restore(self, snap: Dict[str, np.ndarray]) -> None:
        toks = [int(t) for t in np.asarray(snap.get("__tokens__", []), dtype=np.int64).reshape(-1)]
        pos = int(np.asarray(snap["__pos__"]).reshape(-1)[0])
        if pos > self.max_len:
            raise ContextFull(f"快照長度 {pos} 超過上下文上限 {self.max_len}")
        ok = False
        if "__remote__" in snap:
            try:
                ok = int(self._call("restore", handle=int(np.asarray(snap["__remote__"]).reshape(-1)[0]))["pos"]) == pos
            except RemoteServerError:
                ok = False
        if not ok:
            if len(toks) != pos:
                raise ValueError("快照裡沒有遠端快照，也沒有完整的 token，無法還原")
            self._call("reset")
            if toks:
                self._call("feed", ids=toks)
        self.hist, self.pos = toks, pos
