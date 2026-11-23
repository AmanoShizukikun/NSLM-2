"""NS-LM v3 訓練器（預訓練與 SFT 共用）。一般從倉庫根目錄的 train.py 呼叫：

    python train.py                                   # NS-S 預訓練
    python -m nslm.train --model ns-s --data mix_pretrain_zh3 --train pretrain_wsd --out models/ns-s-pretrain

設定檔可以寫短名（ns-s → configs/model/ns-s.yaml）或路徑；設定檔裡的相對路徑一律相對於倉庫根目錄。

- 模型：NSForCausalLM；`--set model.attn_gate=none` 之類的覆寫用於 G2 消融。
- 資料：PackedWindowDataset（文件隔離、可由 step 編號重現）。
- loss：分塊融合 CE（不物化完整 logits）；bf16 autocast＋fp32 master 權重；`precision: fp16`（T4）時加 GradScaler。
- 排程：WSD；優化器：AdamW 或 Muon（2D 隱藏矩陣）＋AdamW。
- checkpoint：模型（safetensors）＋優化器＋各 RNG＋step；中斷後以 `--resume auto` 從最新 checkpoint 逐位元續訓。
- 暫停：在輸出資料夾（或上一層）放一個 PAUSE 檔 → 下一個 step 結束時存檔並乾淨退出。
- 評估：holdout 每個來源的 bits-per-byte（與 tokenizer 無關）。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nslm.data.dataset import PackedWindowDataset, SourceSpec, token_byte_lengths  # noqa: E402
from nslm.modeling import NSConfig, NSForCausalLM, count_parameters  # noqa: E402
from nslm.train.loss import chunked_cross_entropy  # noqa: E402
from nslm.train.optim import build_optimizers, set_lr, wsd_multiplier  # noqa: E402
from nslm.paths import config_path, repo_path, resolve_checkpoint  # noqa: E402


def _load_yaml(path: str) -> Dict[str, Any]:
    return yaml.safe_load(open(path, encoding="utf-8")) or {}


def apply_overrides(cfgs: Dict[str, Dict], sets: List[str]) -> None:
    """`model.attn_gate=none`、`train.optimizer.lr=0.002`；值以 YAML 解析（數字、布林、清單皆可）。"""
    for s in sets or []:
        key, _, val = s.partition("=")
        parts = key.split(".")
        d = cfgs[parts[0]]
        for p in parts[1:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)


def _batch(ds: PackedWindowDataset, start: int, rows: int, device) -> Dict[str, torch.Tensor]:
    items = [ds[(start + r) % len(ds)] for r in range(rows)]
    return {k: torch.stack([it[k] for it in items]).to(device, non_blocking=True) for k in items[0]}


def _rng_state() -> Dict[str, Any]:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: Dict[str, Any]) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    # trainer_state.pt 以 map_location=裝置 載入時，RNG 狀態可能被搬到 GPU；set_rng_state 只接受 CPU ByteTensor
    torch.set_rng_state(st["torch"].cpu())
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in st["cuda"]])


_NOT_ARCH = {"self", "kwargs", "use_cache", "initializer_range"}


def inherit_architecture(model_cfg: Dict, init_from: str, log=print) -> Dict:
    """train.init_from（SFT）：模型結構一律照 checkpoint 自己的 config.json，不照 configs/model 的 YAML。

    2026-11-21：Base2 是局部:全域 3:1（attn_window 128）、rope_theta 2.5e6，但 SFT 預設的 nslm-2-90m.yaml 沒有視窗、rope_theta 1e6。
    兩者的參數形狀完全相同，權重載得進去、也不會報錯，SFT 就會在錯的結構（全 attention、錯的位置編碼）上訓練。
    所以載入權重的訓練，NSConfig 的每個結構欄位都用 checkpoint 的值，有改到的寫進 log。
    """
    import inspect
    path = resolve_checkpoint(repo_path(init_from))
    cfg_file = path / "config.json"
    if not cfg_file.exists():
        return model_cfg
    ck = json.loads(cfg_file.read_text(encoding="utf-8"))
    keys = [k for k in inspect.signature(NSConfig.__init__).parameters if k not in _NOT_ARCH]
    out, changed, default = dict(model_cfg), [], NSConfig().to_dict()
    for k in keys:
        if k in ck and out.get(k, default.get(k)) != ck[k]:
            changed.append(f"{k}: {out.get(k, '（預設）')} → {ck[k]}")
            out[k] = ck[k]
    if changed:
        log(f"[init] 模型結構照 {cfg_file} 改了 {len(changed)} 項：" + "；".join(changed))
    return out


class Trainer:
    def __init__(self, model_cfg: Dict, data_cfg: Dict, train_cfg: Dict, out: str, device: Optional[str] = None,
                 log=print):
        self.mc, self.dc, self.tc = model_cfg, data_cfg, train_cfg
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        seed = int(train_cfg.get("seed", 1234))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.T = int(data_cfg["seq_len"])
        self.rows = int(train_cfg.get("micro_batch_rows", 1))
        self.accum = max(1, int(train_cfg["tokens_per_step"]) // (self.rows * self.T))
        self.total_steps = int(train_cfg.get("max_steps") or int(float(train_cfg["total_tokens"])) // (self.accum * self.rows * self.T))
        root = str(repo_path(data_cfg["packed_root"]))
        specs = [SourceSpec(s["name"], float(s["weight"]), float(s.get("max_epochs", 4)), s.get("min_tw"),
                            str(repo_path(s["root"])) if s.get("root") else None)
                 for s in data_cfg["sources"]]
        self.train_ds = PackedWindowDataset(root, specs, self.T, self.total_steps * self.accum * self.rows,
                                            seed=int(data_cfg.get("seed", seed)), holdout_shards=int(data_cfg.get("holdout_shards", 1)),
                                            holdout_frac=float(data_cfg.get("holdout_frac", 0.02)))
        eval_specs = [SourceSpec(s.name, 1.0, 1.0, root=s.root) for s in specs]
        self.eval_ds = PackedWindowDataset(root, eval_specs, self.T, int(data_cfg.get("eval_windows", 64)),
                                           seed=999, holdout_shards=int(data_cfg.get("holdout_shards", 1)), split="holdout",
                                           holdout_frac=float(data_cfg.get("holdout_frac", 0.02)))
        self.byte_len = torch.as_tensor(token_byte_lengths(str(repo_path(data_cfg["tokenizer"]))), device=self.device)
        if train_cfg.get("init_from"):
            model_cfg = self.mc = inherit_architecture(model_cfg, train_cfg["init_from"], self.log)
        cfg = NSConfig(**model_cfg)
        self.model = NSForCausalLM(cfg).to(self.device)
        if train_cfg.get("gradient_checkpointing"):
            self.model.model.gradient_checkpointing = True
        self.model.train()
        self.opts = build_optimizers(self.model, train_cfg["optimizer"])
        self.step, self.tokens = 0, 0
        precision = train_cfg.get("precision", "bf16")
        if precision not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"precision 只能是 bf16／fp16／fp32：{precision}")
        self.amp = self.device.type == "cuda" and precision in ("bf16", "fp16")
        self.amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        # fp16（T4 等沒有原生 bf16 的 GPU）需要 loss scaling；bf16／fp32 時 scaler 停用，以下呼叫都是原樣通過
        self.scaler = torch.amp.GradScaler("cuda", init_scale=float(train_cfg.get("fp16_init_scale", 2.0 ** 12)),
                                           enabled=self.amp and precision == "fp16")
        self.overflow_steps = 0
        self.chunk = int(train_cfg.get("ce_chunk", 2048))
        self.bad_steps = 0
        sched = train_cfg.get("schedule", {})
        self.warmup = int(sched.get("warmup_steps", max(1, int(self.total_steps * 0.01))))
        self.decay_frac = float(sched.get("decay_fraction", 0.2))
        self.min_ratio = float(sched.get("min_lr_ratio", 0.0))
        self.decay_shape = sched.get("decay_shape", "linear")
        (self.out / "run_config.json").write_text(json.dumps({"model": model_cfg, "data": data_cfg, "train": train_cfg,
                                                              "params": count_parameters(self.model),
                                                              "data_mix_windows": self.train_ds.describe(),
                                                              "accum": self.accum, "total_steps": self.total_steps},
                                                             ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- checkpoint ----------------
    def _ckpts(self) -> List[Path]:
        return sorted(self.out.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]))

    def save(self, tag: Optional[str] = None) -> Path:
        d = self.out / f"ckpt-{self.step:07d}"
        tmp = d.with_name(d.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        self.model.save_pretrained(tmp, safe_serialization=True)
        torch.save({"step": self.step, "tokens": self.tokens, "optimizers": [o.state_dict() for o in self.opts],
                    "rng": _rng_state(), "tag": tag, "scaler": self.scaler.state_dict(),
                    "overflow_steps": self.overflow_steps}, tmp / "trainer_state.pt")
        if d.exists():
            shutil.rmtree(d)
        tmp.rename(d)
        keep = int(self.tc.get("keep_last", 3))
        protected = {p for p in self._ckpts() if (p / "KEEP").exists()}
        if tag:
            (d / "KEEP").write_text(tag, encoding="utf-8")
        for old in [p for p in self._ckpts() if p not in protected and p != d][:-max(0, keep - 1) or None]:
            shutil.rmtree(old, ignore_errors=True)
        return d

    def resume(self, which: str = "auto") -> bool:
        if which == "none":
            self._init_from()
            return False
        path = Path(which) if which != "auto" else (self._ckpts()[-1] if self._ckpts() else None)
        if path is None:
            self._init_from()
            return False
        from safetensors.torch import load_file
        sd = load_file(str(path / "model.safetensors"), device=str(self.device))
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        bad = [m for m in missing if m != "lm_head.weight"]
        if bad or unexpected:
            raise RuntimeError(f"checkpoint 與模型不符：missing={bad[:5]} unexpected={unexpected[:5]}")
        self.model.lm_head.weight = self.model.model.embed_tokens.weight
        st = torch.load(path / "trainer_state.pt", map_location=self.device, weights_only=False)
        for o, s in zip(self.opts, st["optimizers"]):
            o.load_state_dict(s)
        self.step, self.tokens = int(st["step"]), int(st["tokens"])
        _set_rng_state(st["rng"])
        if st.get("scaler") and self.scaler.is_enabled():
            self.scaler.load_state_dict(st["scaler"])
        self.overflow_steps = int(st.get("overflow_steps", 0))
        self.log(f"[resume] 從 {path.name} 續訓（step {self.step}、{self.tokens / 1e9:.3f}B token）")
        return True

    def _pause_file(self) -> Optional[Path]:
        """在 out 或它的上一層放一個名為 PAUSE 的檔 → 下一個 step 結束時存檔並停止（讓出 GPU 給使用者）。"""
        for d in (self.out, self.out.parent):
            f = d / "PAUSE"
            if f.exists():
                return f
        return None

    def _init_from(self) -> None:
        """train.init_from：從預訓練 checkpoint 只載入權重（優化器、step、RNG 重新開始），SFT 用。"""
        src = self.tc.get("init_from")
        if not src:
            return
        path = resolve_checkpoint(repo_path(src))
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"init_from 找不到 model.safetensors：{path}")
        from safetensors.torch import load_file
        sd = load_file(str(path / "model.safetensors"), device=str(self.device))
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        bad = [m for m in missing if m != "lm_head.weight"]
        if bad or unexpected:
            raise RuntimeError(f"init_from 與模型不符：missing={bad[:5]} unexpected={unexpected[:5]}")
        self.model.lm_head.weight = self.model.model.embed_tokens.weight
        self.log(f"[init] 從 {path} 載入權重（優化器與 step 重新開始）")

    # ---------------- 評估 ----------------
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        names = self.eval_ds.source_names
        nll = np.zeros(len(names))
        nbytes = np.zeros(len(names))
        for i in range(len(self.eval_ds)):
            src = int(self.eval_ds.index[i, 0])
            b = _batch(self.eval_ds, i, 1, self.device)
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp):
                h = self.model.forward_hidden(b["input_ids"], b["segment_ids"])
            _, nll_sum, _ = chunked_cross_entropy(h, self.model.lm_head.weight, b["labels"], chunk=self.chunk,
                                                  compute_dtype=self.amp_dtype if self.amp else None)
            tgt = b["labels"][:, 1:]
            nll[src] += float(nll_sum)
            nbytes[src] += float(self.byte_len[tgt.clamp_min(0)][tgt != -100].sum())
        self.model.train()
        out = {f"bpb/{n}": float(nll[i] / math.log(2) / max(1.0, nbytes[i])) for i, n in enumerate(names) if nbytes[i]}
        out["bpb/all"] = float(nll.sum() / math.log(2) / max(1.0, nbytes.sum()))
        return out

    # ---------------- 訓練 ----------------
    def train(self, stop_after: Optional[int] = None) -> Dict[str, float]:
        """stop_after：跑到這個 step 存檔後停止（測試續訓或 Colab 分段用）。"""
        log_every = int(self.tc.get("log_every", 10))
        eval_every = int(self.tc.get("eval_every", 250))
        ckpt_every = int(self.tc.get("checkpoint_every", 500))
        clip = float(self.tc.get("grad_clip", 1.0))
        decay_start = int(self.total_steps * (1 - self.decay_frac))
        metrics_path = self.out / "metrics.csv"
        new_file = not metrics_path.exists()
        mf = open(metrics_path, "a", newline="", encoding="utf-8")
        writer = csv.writer(mf)
        if new_file:
            writer.writerow(["step", "tokens", "loss", "lr", "grad_norm", "tok_per_s", "mem_gb", "eval"])
        self.log(f"[train] {count_parameters(self.model)['total'] / 1e6:.1f}M 參數；{self.total_steps} steps × "
                 f"{self.accum * self.rows * self.T} token；累積 {self.accum}；裝置 {self.device}")
        t_last, tok_last = time.time(), self.tokens
        last_eval: Dict[str, float] = {}
        loss_v = float("nan")
        while self.step < self.total_steps:
            lr = set_lr(self.opts, wsd_multiplier(self.step, self.total_steps, self.warmup, self.decay_frac,
                                                  self.min_ratio, self.decay_shape))
            lr = self.opts[0].param_groups[0]["lr"]
            loss_sum = 0.0
            for micro in range(self.accum):
                b = _batch(self.train_ds, (self.step * self.accum + micro) * self.rows, self.rows, self.device)
                with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp):
                    h = self.model.forward_hidden(b["input_ids"], b["segment_ids"])
                loss, _, _ = chunked_cross_entropy(h, self.model.lm_head.weight, b["labels"], chunk=self.chunk,
                                                  compute_dtype=self.amp_dtype if self.amp else None)
                self.scaler.scale(loss / self.accum).backward()
                loss_sum += float(loss.detach())
            for o in self.opts:
                self.scaler.unscale_(o)
            gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
            loss_v = loss_sum / self.accum
            if self.scaler.is_enabled() and math.isfinite(loss_v) and not torch.isfinite(gnorm):
                for o in self.opts:
                    self.scaler.step(o)  # 偵測到 inf 時不會更新參數
                self.scaler.update()
                for o in self.opts:
                    o.zero_grad(set_to_none=True)
                self.overflow_steps += 1
                if self.overflow_steps <= 20 or self.overflow_steps % 100 == 0:
                    self.log(f"[amp] step {self.step} fp16 梯度溢位，跳過；scale → {self.scaler.get_scale():.0f}"
                             f"（累計 {self.overflow_steps} 次）")
                self.step += 1
                continue
            if not (math.isfinite(loss_v) and torch.isfinite(gnorm)):
                self.bad_steps += 1
                if self.scaler.is_enabled():
                    self.scaler.update()  # 已 unscale_ 過，必須 update 才能進下一步
                for o in self.opts:
                    o.zero_grad(set_to_none=True)
                self.log(f"[warn] step {self.step} 非有限值（loss={loss_v}），跳過（連續 {self.bad_steps} 次）")
                if self.bad_steps >= 3:
                    raise RuntimeError("連續 3 次非有限值，停止訓練；請從上一個 checkpoint 降低學習率續訓")
                self.step += 1
                continue
            self.bad_steps = 0
            for o in self.opts:
                self.scaler.step(o)
            self.scaler.update()
            for o in self.opts:
                o.zero_grad(set_to_none=True)
            self.step += 1
            self.tokens += self.accum * self.rows * self.T
            eval_str = ""
            if self.step % eval_every == 0 or self.step == self.total_steps:
                last_eval = self.evaluate()
                eval_str = json.dumps({k: round(v, 4) for k, v in last_eval.items()})
                self.log(f"[eval] step {self.step}: {eval_str}")
            if self.step % log_every == 0 or eval_str:
                now = time.time()
                tps = (self.tokens - tok_last) / max(1e-6, now - t_last)
                t_last, tok_last = now, self.tokens
                mem = torch.cuda.max_memory_allocated() / 2**30 if self.device.type == "cuda" else 0.0
                if self.device.type == "cuda" and not getattr(self, "_mem_warned", False):
                    total = torch.cuda.get_device_properties(self.device).total_memory
                    if torch.cuda.max_memory_reserved() > 0.92 * total:
                        self._mem_warned = True
                        self.log(f"[warn] 顯存已用 {torch.cuda.max_memory_reserved() / 2**30:.1f}／{total / 2**30:.1f} GB："
                                 "Windows 可能改用系統記憶體而變得極慢。請降低 train.micro_batch_rows 或設 "
                                 "train.gradient_checkpointing=true")
                writer.writerow([self.step, self.tokens, f"{loss_v:.5f}", f"{lr:.3e}", f"{float(gnorm):.3f}",
                                 f"{tps:.0f}", f"{mem:.2f}", eval_str])
                mf.flush()
                self.log(f"[step {self.step}/{self.total_steps}] loss {loss_v:.4f} lr {lr:.2e} gnorm {float(gnorm):.2f} "
                         f"{tps:,.0f} tok/s mem {mem:.1f}GB")
            if self.step % ckpt_every == 0 or self.step == decay_start:
                self.save(tag="decay_start" if self.step == decay_start else None)
            if stop_after is not None and self.step >= stop_after:
                self.save()
                mf.close()
                return {"loss": loss_v, **last_eval}
            pause = self._pause_file()
            if pause is not None and self.step < self.total_steps:
                self.save()
                mf.close()
                self.log(f"[pause] 偵測到 {pause}：已在 step {self.step} 存檔並停止；刪掉這個檔再執行同一個指令即可續訓")
                return {"loss": loss_v, "paused": True, **last_eval}
        self.save(tag="final")
        mf.close()
        return {"loss": loss_v, **last_eval}


def main(argv: Optional[List[str]] = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from nslm.train.winperf import disable_power_throttling
    if disable_power_throttling():
        print("[perf] 已關閉 Windows 對此行程的背景降速（EcoQoS）", flush=True)
    ap = argparse.ArgumentParser(prog="python -m nslm.train")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="auto", help="auto（最新 checkpoint）／none／checkpoint 路徑")
    ap.add_argument("--set", nargs="*", default=[], help="覆寫設定，例如 model.attn_gate=none train.optimizer.lr=0.002")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    cfgs = {k: _load_yaml(str(config_path(k, getattr(args, k)))) for k in ("model", "data", "train")}
    apply_overrides(cfgs, args.set)
    tr = Trainer(cfgs["model"], cfgs["data"], cfgs["train"], args.out, device=args.device)
    tr.resume(args.resume)
    result = tr.train()
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
