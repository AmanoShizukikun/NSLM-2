#!/usr/bin/env python3
"""本機的模型檔案伺服器（開發用）：測試應用程式的「模型下載」頁，不用真的上傳到 GitHub／Hugging Face。

    python apps/nslm-app/scripts/serve_models.py --root <資料夾> --port 8793 [--kbps 20000]

和 `python -m http.server` 的差別：支援 HTTP Range（續傳要用），可以限速（看得到進度、來得及按取消）。
只給讀、只綁 127.0.0.1（`--host 0.0.0.0` 才讓區域網路的手機連得到）。

資料夾的擺法照清單的路徑（`make_manifest.py` 的規則）：
    <root>/manifest.json
    <root>/github/<模型名稱>/<檔名>          ← --github http://127.0.0.1:8793/github
    <root>/huggingface/<模型名稱>/<檔名>     ← --huggingface http://127.0.0.1:8793/huggingface
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote


def make_handler(root: Path, kbps: int):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(time.strftime("%H:%M:%S ") + fmt % args + (f"  Range: {self.headers.get('Range')}" if self.headers.get("Range") else ""), flush=True)

        def do_HEAD(self):
            self.do_GET(head=True)

        def do_GET(self, head: bool = False):
            rel = unquote(self.path.split("?")[0]).lstrip("/")
            path = Path(os.path.normpath(root / rel))
            if root not in path.parents or not path.is_file():
                self.send_error(404, "not found")
                return
            size = path.stat().st_size
            start, status = 0, 200
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes=") and rng.endswith("-"):
                try:
                    start = int(rng[6:-1])
                except ValueError:
                    start = 0
                if start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
            self.send_response(status)
            self.send_header("Content-Type", "application/json" if path.suffix == ".json" else "application/octet-stream")
            self.send_header("Content-Length", str(size - start))
            self.send_header("Accept-Ranges", "bytes")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
            self.end_headers()
            if head:
                return
            block = 64 * 1024
            with path.open("rb") as f:
                f.seek(start)
                try:
                    while chunk := f.read(block):
                        self.wfile.write(chunk)
                        if kbps:
                            time.sleep(len(chunk) / (kbps * 1000))
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return

    return Handler


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8793)
    ap.add_argument("--kbps", type=int, default=0, help="限速（每秒幾 KB；0＝不限）")
    a = ap.parse_args()
    root = Path(os.path.abspath(a.root))
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(root, a.kbps))
    srv.daemon_threads = True
    print(f"模型檔案伺服器：http://{a.host}:{a.port}/  ←  {root}" + (f"（限速 {a.kbps} KB/秒）" if a.kbps else ""), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
