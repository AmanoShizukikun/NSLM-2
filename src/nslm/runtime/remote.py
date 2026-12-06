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
    can_truncate = True

    def __init__(self, address: str, authkey: bytes, timeout: float = 180.0, retries: int = 2):
        self.address, self.authkey, self.timeout, self.retries = parse_address(address), authkey, float(timeout), int(retries)
        self.conn = None
        self.hist: List[int] = []
        self.pos = 0
        self.info = self._connect()
        self.max_len = int(self.info["max_len"])
        self.prefill_chunk = int(self.info.get("prefill_chunk") or 64)
        self.remote_truncate = bool(self.info.get("can_truncate"))
        self.model_name = str(self.info.get("model") or "")
        self.stats = {"reconnects": 0, "replayed_tokens": 0, "bytes_in": 0}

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

    def __del__(self):
        try:
            self.close()
        except Exception:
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
        last = None
        for attempt in range(self.retries + 1):
            try:
                if self.conn is None:
                    self._reconnect()
                return self._call_once(*msg)
            except RemoteError:
                raise
            except (OSError, EOFError, TimeoutError) as e:
                last = e
                self.close()
                time.sleep(min(2.0 * (attempt + 1), 5.0))
        raise ConnectionError(f"連不上遠端引擎 {self.address}：{last}")

    def _reconnect(self) -> None:
        self._connect()
        self.stats["reconnects"] += 1
        if self.hist:
            self._call_once("reset")
            self._call_once("feed", list(self.hist))
            self.stats["replayed_tokens"] += len(self.hist)

    def _reset(self) -> None:
        self._call("reset")
        self.hist = []

    def feed(self, ids: Sequence[int]) -> np.ndarray:
        ids = [int(t) for t in np.asarray(ids, dtype=np.int64).reshape(-1)]
        if not ids:
            raise ValueError("feed 至少要一個 token")
        if self.pos + len(ids) > self.max_len:
            raise ContextFull(f"上下文已滿：{self.pos} + {len(ids)} > {self.max_len}")
        logits = self._call("feed", ids)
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
            except RemoteError:
                ok = False
        if not ok:
            if len(toks) != pos:
                raise ValueError("快照裡沒有遠端快照，也沒有完整的 token，無法還原")
            self._call("reset")
            if toks:
                self._call("feed", toks)
        self.hist, self.pos = toks, pos


class RemoteServerError(RuntimeError):
    def __init__(self, status: int, kind: str, msg: str):
        super().__init__(f"{status} {kind}: {msg}")
        self.status, self.kind = status, kind


def http_json(base_url: str, path: str, body: Optional[Dict] = None, api_key: Optional[str] = None, timeout: float = 15.0):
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
    can_truncate = True

    def __init__(self, base_url: str, model: Optional[str] = None, api_key: Optional[str] = None, timeout: float = 180.0,
                 retries: int = 2, n_ctx: Optional[int] = None):
        from urllib.parse import urlsplit
        u = urlsplit(base_url if "://" in base_url else "http://" + base_url)
        if u.scheme not in ("http", "https"):
            raise ValueError(f"不支援的網址：{base_url}")
        self.base_url, self.scheme, self.host, self.prefix = base_url.rstrip("/"), u.scheme, u.netloc, u.path.rstrip("/")
        self.model, self.api_key, self.timeout, self.retries = model, api_key, float(timeout), int(retries)
        self.n_ctx = n_ctx
        self.conn = None
        self.session: Optional[str] = None
        self.hist: List[int] = []
        self.pos = 0
        self.stats = {"reconnects": 0, "replayed_tokens": 0, "bytes_in": 0}
        info = self._open()
        self.max_len = int(info["max_len"])
        self.prefill_chunk = int(info.get("prefill_chunk") or 64)
        self.model_name = str(info.get("model") or model or "")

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
            except Exception:
                pass
        self.session = None
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
        self.conn = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _open(self) -> Dict:
        body = {"model": self.model} if self.model else {}
        if self.n_ctx:
            body["n_ctx"] = int(self.n_ctx)
        info = self._http("/nslm/engine/open", body)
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
                self.session = None
            except (OSError, TimeoutError) as e:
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
