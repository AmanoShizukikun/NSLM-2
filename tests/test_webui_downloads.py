import hashlib
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nslm.runtime import downloads as D

CONFIG = json.dumps({"model_type": "nslm"}).encode()
SAFETENSORS = {"config.json": CONFIG, "model.safetensors": b"weights" * 1000, "tokenizer.json": b"{}"}
GGUF = {"config.json": CONFIG, "m-Q8_0.gguf": b"GGUF" * 500, "tokenizer.json": b"{}"}


class Files(BaseHTTPRequestHandler):
    store: dict = {}
    ranges: list = []
    ignore_range = False
    slow = False

    def do_GET(self):
        data = self.store.get(self.path)
        if data is None:
            self.send_error(404)
            return
        rng = self.headers.get("Range")
        self.ranges.append((self.path, rng))
        start = int(rng[6:-1]) if rng and not self.ignore_range else 0
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        body = data[start:]
        step = 64 << 10 if self.slow else len(body) or 1
        for i in range(0, len(body), step):
            self.wfile.write(body[i:i + step])
            if self.slow:
                time.sleep(0.01)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    Files.store, Files.ranges, Files.ignore_range, Files.slow = {}, [], False, False
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Files)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def publish(base, tmp_path, models, **extra):
    entries = []
    for mid, files in models.items():
        listed = []
        for name, data in files.items():
            Files.store[f"/{mid}/{name}"] = data
            listed.append({"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "test": f"{mid}/{name}"})
        entries.append({"id": mid, "title": mid, "files": listed, **extra.get(mid, {})})
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"format": "nslm-models/1", "sources": {"test": base}, "models": entries}), encoding="utf-8")
    return path


def wait(dl, mid):
    for _ in range(200):
        job = dl.jobs[mid]
        if job.finished:
            return job
        time.sleep(0.05)
    raise AssertionError(f"{mid} 沒有下載完")


def states(dl, gguf=True):
    return {m["id"]: m["state"] for m in dl.listing(gguf=gguf)}


def test_downloads_safetensors_then_gguf_into_its_folder(server, tmp_path):
    onnx = {"ns_export.json": b"{}", "model.onnx": b"x", "tokenizer.json": b"{}"}
    manifest = publish(server, tmp_path, {"NSLM-2-90M-T": SAFETENSORS, "NSLM-2-90M-T-GGUF": GGUF, "NSLM-2-90M-T-ONNX": onnx})
    models, added = tmp_path / "models", []
    dl = D.Downloads(models, manifest, lambda entry, dest: added.append((entry["id"], dest)))
    assert states(dl) == {"NSLM-2-90M-T": "available", "NSLM-2-90M-T-GGUF": "needs_base"}
    assert states(dl, gguf=False) == {"NSLM-2-90M-T": "available"}
    with pytest.raises(D.DownloadError, match="先下載 NSLM-2-90M-T"):
        dl.start("NSLM-2-90M-T-GGUF")
    with pytest.raises(D.DownloadError, match="沒有可以下載"):
        dl.start("NSLM-2-90M-T-ONNX")

    dl.start("NSLM-2-90M-T")
    job = wait(dl, "NSLM-2-90M-T")
    dest = models / "NSLM-2-90M-T"
    assert job.error == "" and job.done_bytes == job.all_bytes == sum(map(len, SAFETENSORS.values()))
    assert added == [("NSLM-2-90M-T", dest)] and (dest / "model.safetensors").read_bytes() == SAFETENSORS["model.safetensors"]
    assert json.loads((dest / D.IMPORT_MARK).read_text(encoding="utf-8")) == {"format": "safetensors"}
    assert not (models / D.INCOMING / "NSLM-2-90M-T").exists()

    dl.start("NSLM-2-90M-T-GGUF")
    assert wait(dl, "NSLM-2-90M-T-GGUF").error == ""
    assert (dest / "gguf" / "m-Q8_0.gguf").read_bytes() == GGUF["m-Q8_0.gguf"] and (dest / "model.safetensors").is_file()
    assert states(dl) == {"NSLM-2-90M-T": "installed", "NSLM-2-90M-T-GGUF": "installed"}

    dl.start("NSLM-2-90M-T")
    assert wait(dl, "NSLM-2-90M-T").error == "" and (dest / "gguf" / "m-Q8_0.gguf").is_file(), "重新下載模型時保留它的 GGUF"


def test_resumes_partial_files_and_restarts_when_range_is_ignored(server, tmp_path):
    manifest = publish(server, tmp_path, {"NSLM-2-90M-T": SAFETENSORS})
    staging = tmp_path / "models" / D.INCOMING / "NSLM-2-90M-T"
    staging.mkdir(parents=True)
    (staging / "model.safetensors.part").write_bytes(SAFETENSORS["model.safetensors"][:1234])
    dl = D.Downloads(tmp_path / "models", manifest, lambda *_: None)
    dl.start("NSLM-2-90M-T")
    assert wait(dl, "NSLM-2-90M-T").error == ""
    assert ("/NSLM-2-90M-T/model.safetensors", "bytes=1234-") in Files.ranges

    Files.ignore_range = True
    staging.mkdir(parents=True)
    (staging / "model.safetensors.part").write_bytes(b"stale")
    (tmp_path / "models" / "NSLM-2-90M-T" / "model.safetensors").unlink()
    dl.start("NSLM-2-90M-T")
    assert wait(dl, "NSLM-2-90M-T").error == ""
    assert (tmp_path / "models" / "NSLM-2-90M-T" / "model.safetensors").read_bytes() == SAFETENSORS["model.safetensors"]


def test_rejects_bad_hashes_foreign_folders_and_other_model_types(server, tmp_path):
    manifest = publish(server, tmp_path, {"NSLM-2-90M-T": SAFETENSORS, "NSLM-2-90M-X": {**SAFETENSORS, "config.json": b'{"model_type": "llama"}'}})
    Files.store["/NSLM-2-90M-T/model.safetensors"] = b"tampered" * 875
    models = tmp_path / "models"
    dl = D.Downloads(models, manifest, lambda *_: pytest.fail("不該安裝"))
    dl.start("NSLM-2-90M-T")
    assert "SHA-256" in wait(dl, "NSLM-2-90M-T").error
    assert not (models / "NSLM-2-90M-T").exists() and not (models / D.INCOMING / "NSLM-2-90M-T" / "model.safetensors.part").exists()
    dl.start("NSLM-2-90M-X")
    assert "model_type" in wait(dl, "NSLM-2-90M-X").error and not (models / "NSLM-2-90M-X").exists()

    training = models / "NSLM-2-90M-T"
    (training / "ckpt-0001").mkdir(parents=True)
    assert states(dl)["NSLM-2-90M-T"] == "taken"
    with pytest.raises(D.DownloadError, match="不會蓋掉"):
        dl.start("NSLM-2-90M-T")
    assert (training / "ckpt-0001").is_dir()


def test_cancel_keeps_the_partial_file_for_the_next_try(server, tmp_path):
    big = {**SAFETENSORS, "model.safetensors": b"w" * (8 << 20)}
    manifest = publish(server, tmp_path, {"NSLM-2-90M-T": big})
    Files.slow = True
    installed = []
    dl = D.Downloads(tmp_path / "models", manifest, lambda entry, dest: installed.append(dest))
    job = dl.start("NSLM-2-90M-T")
    for _ in range(200):
        if job.file == "model.safetensors" and job.done_bytes > len(CONFIG):
            break
        time.sleep(0.02)
    assert dl.cancel("NSLM-2-90M-T") is True
    assert wait(dl, "NSLM-2-90M-T").error == D.CANCELLED and not installed
    part = tmp_path / "models" / D.INCOMING / "NSLM-2-90M-T" / "model.safetensors.part"
    have = part.stat().st_size
    assert 0 < have < len(big["model.safetensors"]) and dl.cancel("NSLM-2-90M-T") is False
    Files.slow = False
    dl.start("NSLM-2-90M-T")
    assert wait(dl, "NSLM-2-90M-T").error == "" and len(installed) == 1
    assert ("/NSLM-2-90M-T/model.safetensors", f"bytes={have}-") in Files.ranges


def test_manifest_and_url_checks(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "nslm-models/1", "models": [{"id": "../x", "files": []}]}), encoding="utf-8")
    with pytest.raises(D.DownloadError, match="不能用的名稱"):
        D.load_manifest(bad)
    bad.write_text(json.dumps({"format": "nslm-models/9", "models": []}), encoding="utf-8")
    with pytest.raises(D.DownloadError, match="nslm-models/1"):
        D.load_manifest(bad)
    manifest = {"sources": {"hf": "https://huggingface.co"}}
    assert D.file_url(manifest, {"name": "a", "hf": "o/r/resolve/main/a"}) == "https://huggingface.co/o/r/resolve/main/a"
    for f in ({"name": "a", "hf": "o/../../a"}, {"name": "a", "url": "file:///etc/passwd"}, {"name": "a"}):
        with pytest.raises(D.DownloadError):
            D.file_url(manifest, f)


def test_builtin_manifest_offers_the_release_to_the_webui():
    dl = D.Downloads(ROOT / "nonexistent-models", ROOT / "apps" / "nslm-app" / "crates" / "nslm-core" / "data" / "models.json", lambda *_: None)
    listed = {m["id"]: (m["format"], m["base"]) for m in dl.listing(gguf=True)}
    assert listed["NSLM-2-90M-1206"] == ("safetensors", None) and listed["NSLM-2-90M-1206-GGUF"] == ("gguf", "NSLM-2-90M-1206")
    assert "NSLM-2-90M-1206-ONNX" not in listed and "NSLM-2-90M-Base" in listed


def test_registry_finds_downloaded_folders_and_ranks_the_release_first(tmp_path):
    from nslm.runtime.service import ModelRegistry
    for name, files in (("NSLM-2-90M-r7", ["ckpt-0001/model.safetensors"]), ("NSLM-2-90M-Base", ["model.safetensors"]), ("NSLM-2-90M-x", ["notes.txt"])):
        for f in files:
            (tmp_path / "models" / name / f).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / "models" / name / f).write_bytes(b"")
    reg = ModelRegistry(tmp_path, None, None, idle_unload=0, remotes_file=tmp_path / "remotes.json", cache_dir=tmp_path / "cache")
    assert list(reg.models) == ["NSLM-2-90M-r7", "NSLM-2-90M-Base"]
    reg.add_local("NSLM-2-90M-1206", tmp_path / "models" / "NSLM-2-90M-1206")
    assert list(reg.models) == ["NSLM-2-90M-1206", "NSLM-2-90M-r7", "NSLM-2-90M-Base"]
