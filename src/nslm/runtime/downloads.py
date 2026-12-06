from __future__ import annotations

import hashlib
import http.client
import json
import re
import shutil
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

MANIFEST_FORMAT = "nslm-models/1"
IMPORT_MARK = "ns_import.json"
INCOMING = ".incoming"
GGUF_DIR = "gguf"
GGUF_TAG = "-GGUF"
MODEL_TYPE = "nslm"
SAFETENSORS_FILES = ("config.json", "model.safetensors", "tokenizer.json")
GGUF_FILES = ("config.json", "tokenizer.json")
SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,119}$")
CHUNK = 1 << 20
TIMEOUT = 60
USER_AGENT = "nslm-webui"
CANCELLED = "已取消"
NETWORK_ERRORS = (OSError, http.client.HTTPException)


class DownloadError(RuntimeError):
    pass


def load_manifest(path: Path) -> Dict[str, Any]:
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise DownloadError(f"讀不到模型清單 {path}（{e}）") from e
    if manifest.get("format") != MANIFEST_FORMAT:
        raise DownloadError(f"模型清單的格式是「{manifest.get('format')}」，這個版本只認得「{MANIFEST_FORMAT}」")
    for entry in manifest.get("models", []):
        names = [entry.get("id", "")] + [f.get("name", "") for f in entry.get("files", [])]
        if not all(SAFE_NAME.match(n) for n in names):
            raise DownloadError(f"模型清單裡有不能用的名稱：{entry.get('id')!r}")
    return manifest


def required(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [f for f in entry["files"] if not f.get("optional")]


def entry_format(entry: Dict[str, Any]) -> Optional[str]:
    names = {f["name"] for f in required(entry)}
    if set(SAFETENSORS_FILES) <= names:
        return "safetensors"
    if set(GGUF_FILES) <= names and any(n.lower().endswith(".gguf") for n in names):
        return "gguf"
    return None


def base_id(model_id: str) -> str:
    return model_id[: -len(GGUF_TAG)] if model_id.endswith(GGUF_TAG) else model_id


def target_dir(models_dir: Path, entry: Dict[str, Any]) -> Path:
    if entry_format(entry) == "gguf":
        return models_dir / base_id(entry["id"]) / GGUF_DIR
    return models_dir / entry["id"]


def file_url(manifest: Dict[str, Any], f: Dict[str, Any]) -> str:
    url = f.get("url")
    if not url:
        source = next((s for s in manifest.get("sources", {}) if f.get(s)), None)
        if source is None:
            raise DownloadError(f"{f['name']} 在清單裡沒有下載位置")
        path = str(f[source])
        if "://" in path or ".." in path.split("/"):
            raise DownloadError(f"{f['name']} 的路徑不能用：{path}")
        url = manifest["sources"][source].rstrip("/") + "/" + path.lstrip("/")
    if not url.startswith(("https://", "http://")):
        raise DownloadError(f"只支援 http／https 的網址：{url}")
    return url


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Job:
    id: str
    all_bytes: int
    done_bytes: int = 0
    file: str = ""
    error: str = ""
    finished: bool = False
    cancel: threading.Event = field(default_factory=threading.Event)

    def view(self) -> Dict[str, Any]:
        return {"done": self.done_bytes, "all": self.all_bytes, "file": self.file, "error": self.error, "finished": self.finished}


def fetch_file(url: str, part: Path, size: int, job: Job, done_before: int) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        headers = {"User-Agent": USER_AGENT, **({"Range": f"bytes={have}-"} if have else {})}
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT) as resp:
            if have and resp.status != 206:
                have = 0
            with part.open("ab" if have else "wb") as out:
                while chunk := resp.read(CHUNK):
                    if job.cancel.is_set():
                        raise DownloadError(CANCELLED)
                    out.write(chunk)
                    have += len(chunk)
                    job.done_bytes = done_before + have
    if have != size:
        raise DownloadError(f"{part.name[:-5]} 只下載到 {have}／{size} 位元組；再按一次下載會接著來")


def check_config(staging: Path) -> None:
    try:
        config = json.loads((staging / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise DownloadError(f"config.json 讀不懂（{e}）") from e
    if config.get("model_type") != MODEL_TYPE:
        raise DownloadError(f"config.json 的 model_type 是 {config.get('model_type')!r}，不是 NSLM 的模型")


def install(staging: Path, dest: Path) -> None:
    if dest.exists() and not (dest / IMPORT_MARK).is_file():
        raise DownloadError(f"{dest} 已經有不是從這裡下載的檔案，不會蓋掉")
    old = staging.with_name(staging.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if (dest / GGUF_DIR).is_dir() and not (staging / GGUF_DIR).exists():
            (dest / GGUF_DIR).replace(staging / GGUF_DIR)
        dest.replace(old)
    staging.replace(dest)
    if old.exists():
        shutil.rmtree(old)


class Downloads:
    def __init__(self, models_dir: Path, manifest_path: Path, on_installed: Callable[[Dict[str, Any], Path], None]):
        self.models_dir, self.manifest_path, self.on_installed = Path(models_dir), Path(manifest_path), on_installed
        self.jobs: Dict[str, Job] = {}
        self.lock = threading.Lock()

    def state(self, entry: Dict[str, Any]) -> str:
        dest = target_dir(self.models_dir, entry)
        if (dest / IMPORT_MARK).is_file():
            return "installed"
        if dest.exists():
            return "taken"
        if entry_format(entry) == "gguf" and not dest.parent.is_dir():
            return "needs_base"
        return "available"

    def listing(self, gguf: bool) -> List[Dict[str, Any]]:
        out = []
        for entry in load_manifest(self.manifest_path).get("models", []):
            fmt = entry_format(entry)
            if fmt is None or (fmt == "gguf" and not gguf):
                continue
            job = self.jobs.get(entry["id"])
            out.append({"id": entry["id"], "title": entry.get("title") or entry["id"], "description": entry.get("description", ""),
                        "license": entry.get("license", ""), "format": fmt, "size": sum(f["size"] for f in required(entry)),
                        "base": base_id(entry["id"]) if fmt == "gguf" else None, "state": self.state(entry),
                        "job": job.view() if job else None})
        return out

    def start(self, model_id: str) -> Job:
        manifest = load_manifest(self.manifest_path)
        entry = next((m for m in manifest.get("models", []) if m["id"] == model_id), None)
        if entry is None or entry_format(entry) is None:
            raise DownloadError(f"清單裡沒有可以下載的 {model_id}")
        state = self.state(entry)
        if state == "taken":
            raise DownloadError(f"{target_dir(self.models_dir, entry)} 已經有同名的模型（不是從這裡下載的），不會蓋掉")
        if state == "needs_base":
            raise DownloadError(f"先下載 {base_id(model_id)}：GGUF 會放在它的資料夾裡")
        with self.lock:
            job = self.jobs.get(model_id)
            if job and not job.finished:
                return job
            job = self.jobs[model_id] = Job(model_id, sum(f["size"] for f in required(entry)))
        threading.Thread(target=self._run, args=(manifest, entry, job), daemon=True).start()
        return job

    def cancel(self, model_id: str) -> bool:
        job = self.jobs.get(model_id)
        if job is None or job.finished:
            return False
        job.cancel.set()
        return True

    def _run(self, manifest: Dict[str, Any], entry: Dict[str, Any], job: Job) -> None:
        try:
            dest = self.fetch(manifest, entry, job)
            self.on_installed(entry, dest)
        except DownloadError as e:
            job.error = str(e)
        except NETWORK_ERRORS as e:
            job.error = f"下載 {job.file} 失敗（{e}）；再按一次下載會接著來"
        finally:
            job.finished = True

    def fetch(self, manifest: Dict[str, Any], entry: Dict[str, Any], job: Job) -> Path:
        staging = self.models_dir / INCOMING / entry["id"]
        staging.mkdir(parents=True, exist_ok=True)
        done = 0
        for f in required(entry):
            job.file = f["name"]
            final, part = staging / f["name"], staging / (f["name"] + ".part")
            if not (final.is_file() and final.stat().st_size == f["size"] and sha256(final) == f["sha256"].lower()):
                fetch_file(file_url(manifest, f), part, f["size"], job, done)
                if sha256(part) != f["sha256"].lower():
                    part.unlink()
                    raise DownloadError(f"{f['name']} 的 SHA-256 和清單不一樣（下載到的檔已刪除），再按一次下載")
                part.replace(final)
            done += f["size"]
            job.done_bytes = done
        check_config(staging)
        (staging / IMPORT_MARK).write_text(json.dumps({"format": entry_format(entry)}), encoding="utf-8")
        dest = target_dir(self.models_dir, entry)
        install(staging, dest)
        return dest
