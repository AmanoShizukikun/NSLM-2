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

from nslm.data.dataset import PackedWindowDataset, SourceSpec, token_byte_lengths
from nslm.modeling import NSConfig, NSForCausalLM, count_parameters
from nslm.train.loss import chunked_cross_entropy
from nslm.train.optim import build_optimizers, set_lr, wsd_multiplier
from nslm.paths import config_path, repo_path, resolve_checkpoint


def _load_yaml(path: str) -> Dict[str, Any]:
    return yaml.safe_load(open(path, encoding="utf-8")) or {}


def apply_overrides(cfgs: Dict[str, Dict], sets: List[str]) -> None:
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
    torch.set_rng_state(st["torch"].cpu())
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in st["cuda"]])


def _dist_setup(device: Optional[str]):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world <= 1:
        return 0, 1, device
    import torch.distributed as dist
    local = int(os.environ.get("LOCAL_RANK", str(rank)))
    if device in (None, "cuda") and torch.cuda.is_available():
        device = f"cuda:{local % torch.cuda.device_count()}"
        torch.cuda.set_device(device)
    elif device is None:
        device = "cpu"
    if not dist.is_initialized():
        backend = os.environ.get("NSLM_DIST_BACKEND") or (
            "nccl" if torch.device(device).type == "cuda" and dist.is_nccl_available() else "gloo")
        init = os.environ.get("NSLM_DIST_INIT")
        if init:
            dist.init_process_group(backend, init_method=init, rank=rank, world_size=world)
        else:
            dist.init_process_group(backend)
    return rank, world, device


_NOT_ARCH = {"self", "kwargs", "use_cache", "initializer_range"}


def inherit_architecture(model_cfg: Dict, init_from: str, log=print) -> Dict:
    path = resolve_checkpoint(repo_path(init_from))
    cfg_file = path / "config.json"
    if not cfg_file.exists():
        return model_cfg
    out = dict(model_cfg)
    changed = arch_diff(out, json.loads(cfg_file.read_text(encoding="utf-8")))
    for k, (_, want) in changed.items():
        out[k] = want
    if changed:
        log(f"[init] 模型結構照 {cfg_file} 改了 {len(changed)} 項：" + "；".join(f"{k}: {a} → {b}" for k, (a, b) in changed.items()))
    return out


def arch_diff(model_cfg: Dict, ckpt_cfg: Dict) -> Dict:
    import inspect
    default = NSConfig().to_dict()
    out = {}
    for k in inspect.signature(NSConfig.__init__).parameters:
        if k in _NOT_ARCH or k not in default:
            continue
        have, want = model_cfg.get(k, default[k]), ckpt_cfg.get(k, default[k])
        if have != want:
            out[k] = (have, want)
    return out


class Trainer:
    def __init__(self, model_cfg: Dict, data_cfg: Dict, train_cfg: Dict, out: str, device: Optional[str] = None,
                 log=print):
        self.mc, self.dc, self.tc = model_cfg, data_cfg, train_cfg
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.rank, self.world, device = _dist_setup(device)
        self.is_main = self.rank == 0
        self.log = log if self.is_main else (lambda *a, **k: None)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._comm_cpu = False
        if self.world > 1:
            import torch.distributed as dist
            self._comm_cpu = self.device.type == "cuda" and dist.get_backend() == "gloo"
        seed = int(train_cfg.get("seed", 1234))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.T = int(data_cfg["seq_len"])
        self.rows = int(train_cfg.get("micro_batch_rows", 1))
        self.accum_global = max(1, int(train_cfg["tokens_per_step"]) // (self.rows * self.T))
        if self.accum_global % self.world:
            raise ValueError(f"tokens_per_step（{train_cfg['tokens_per_step']}）÷（micro_batch_rows {self.rows} × seq_len {self.T}）"
                             f"＝{self.accum_global}，不能被卡數 {self.world} 整除；請調整 train.tokens_per_step 或 train.micro_batch_rows")
        self.accum = self.accum_global // self.world
        self.step_tokens = self.accum_global * self.rows * self.T
        self.total_steps = int(train_cfg.get("max_steps") or int(float(train_cfg["total_tokens"])) // self.step_tokens)
        root = str(repo_path(data_cfg["packed_root"]))
        specs = [SourceSpec(s["name"], float(s["weight"]), float(s.get("max_epochs", 4)), s.get("min_tw"),
                            str(repo_path(s["root"])) if s.get("root") else None)
                 for s in data_cfg["sources"]]
        self.train_ds = PackedWindowDataset(root, specs, self.T, self.total_steps * self.accum_global * self.rows,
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
        if self.world > 1:
            import torch.distributed as dist
            with torch.no_grad():
                for t in list(self.model.parameters()) + list(self.model.buffers()):
                    self._comm(t.data, "broadcast")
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
        if self.is_main:
            (self.out / "run_config.json").write_text(json.dumps({"model": model_cfg, "data": data_cfg, "train": train_cfg,
                                                                  "params": count_parameters(self.model),
                                                                  "data_mix_windows": self.train_ds.describe(),
                                                                  "accum": self.accum_global, "world_size": self.world,
                                                                  "total_steps": self.total_steps},
                                                                 ensure_ascii=False, indent=2), encoding="utf-8")

    def _ckpts(self) -> List[Path]:
        return sorted(self.out.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]))

    def _comm(self, t: torch.Tensor, kind: str) -> None:
        import torch.distributed as dist
        x = t.cpu() if self._comm_cpu else t
        if kind == "all_reduce":
            dist.all_reduce(x)
        else:
            dist.broadcast(x, 0)
        if self._comm_cpu:
            t.copy_(x)

    def _barrier(self) -> None:
        if self.world > 1:
            import torch.distributed as dist
            dist.barrier()

    def _allreduce_grads(self, bucket_mb: int = 128) -> None:
        if self.world == 1:
            return
        import torch.distributed as dist
        from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
        grads = []
        for p in self.model.parameters():
            if p.requires_grad:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                grads.append(p.grad)

        def flush(bucket):
            flat = _flatten_dense_tensors(bucket)
            self._comm(flat, "all_reduce")
            flat.div_(self.world)
            for g, s in zip(bucket, _unflatten_dense_tensors(flat, bucket)):
                g.copy_(s)

        bucket, size, cap = [], 0, bucket_mb * 2**20
        for g in grads:
            if bucket and (g.dtype != bucket[0].dtype or size >= cap):
                flush(bucket)
                bucket, size = [], 0
            bucket.append(g)
            size += g.numel() * g.element_size()
        if bucket:
            flush(bucket)

    def _mean(self, x: float) -> float:
        if self.world == 1:
            return x
        import torch.distributed as dist
        t = torch.tensor([x], dtype=torch.float64, device=self.device)
        self._comm(t, "all_reduce")
        return float(t) / self.world

    def _any(self, flag: bool) -> bool:
        if self.world == 1:
            return flag
        import torch.distributed as dist
        t = torch.tensor([1.0 if flag else 0.0], device=self.device)
        self._comm(t, "broadcast")
        return bool(t.item())

    def save(self, tag: Optional[str] = None) -> Path:
        d = self.out / f"ckpt-{self.step:07d}"
        if not self.is_main:
            self._barrier()
            return d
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
        self._barrier()
        return d

    def resume(self, which: str = "auto") -> bool:
        if which == "none":
            self._init_from()
            return False
        path = Path(which) if which != "auto" else (self._ckpts()[-1] if self._ckpts() else None)
        if path is None:
            self._init_from()
            return False
        if (path / "config.json").exists():
            diff = arch_diff(self.mc, json.loads((path / "config.json").read_text(encoding="utf-8")))
            if diff:
                raise RuntimeError(f"{path} 的模型結構和這次的模型設定不同：" + "；".join(
                    f"{k}（設定 {a}／checkpoint {b}）" for k, (a, b) in diff.items())
                    + "。續訓要用當初的模型設定；要拿這份權重當起點另外訓練，用 --init 並換一個輸出資料夾。")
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
        for d in (self.out, self.out.parent):
            f = d / "PAUSE"
            if f.exists():
                return f
        return None

    def _init_from(self) -> None:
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

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        names = self.eval_ds.source_names
        nll = np.zeros(len(names))
        nbytes = np.zeros(len(names))
        for i in range(self.rank, len(self.eval_ds), self.world):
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
        if self.world > 1:
            import torch.distributed as dist
            t = torch.tensor(np.concatenate([nll, nbytes]), dtype=torch.float64, device=self.device)
            self._comm(t, "all_reduce")
            t = t.cpu().numpy()
            nll, nbytes = t[:len(names)], t[len(names):]
        out = {f"bpb/{n}": float(nll[i] / math.log(2) / max(1.0, nbytes[i])) for i, n in enumerate(names) if nbytes[i]}
        out["bpb/all"] = float(nll.sum() / math.log(2) / max(1.0, nbytes.sum()))
        return out

    def train(self, stop_after: Optional[int] = None) -> Dict[str, float]:
        log_every = int(self.tc.get("log_every", 10))
        eval_every = int(self.tc.get("eval_every", 250))
        ckpt_every = int(self.tc.get("checkpoint_every", 500))
        clip = float(self.tc.get("grad_clip", 1.0))
        decay_start = int(self.total_steps * (1 - self.decay_frac))
        metrics_path = self.out / "metrics.csv"
        new_file = not metrics_path.exists()
        mf = open(metrics_path, "a", newline="", encoding="utf-8") if self.is_main else open(os.devnull, "w")
        writer = csv.writer(mf)
        if new_file and self.is_main:
            writer.writerow(["step", "tokens", "loss", "lr", "grad_norm", "tok_per_s", "mem_gb", "eval"])
        self.log(f"[train] {count_parameters(self.model)['total'] / 1e6:.1f}M 參數；{self.total_steps} steps × "
                 f"{self.step_tokens} token；累積 {self.accum_global}；裝置 {self.device}"
                 + (f"；{self.world} 張卡（每張卡累積 {self.accum}）" if self.world > 1 else ""))
        t_last, tok_last = time.time(), self.tokens
        last_eval: Dict[str, float] = {}
        loss_v = float("nan")
        while self.step < self.total_steps:
            lr = set_lr(self.opts, wsd_multiplier(self.step, self.total_steps, self.warmup, self.decay_frac,
                                                  self.min_ratio, self.decay_shape))
            lr = self.opts[0].param_groups[0]["lr"]
            loss_sum = 0.0
            for micro in range(self.accum):
                g = micro * self.world + self.rank
                b = _batch(self.train_ds, (self.step * self.accum_global + g) * self.rows, self.rows, self.device)
                with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp):
                    h = self.model.forward_hidden(b["input_ids"], b["segment_ids"])
                loss, _, _ = chunked_cross_entropy(h, self.model.lm_head.weight, b["labels"], chunk=self.chunk,
                                                  compute_dtype=self.amp_dtype if self.amp else None)
                self.scaler.scale(loss / self.accum).backward()
                loss_sum += float(loss.detach())
            self._allreduce_grads()
            for o in self.opts:
                self.scaler.unscale_(o)
            gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
            loss_v = self._mean(loss_sum / self.accum)
            if self.scaler.is_enabled() and math.isfinite(loss_v) and not torch.isfinite(gnorm):
                for o in self.opts:
                    self.scaler.step(o)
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
                    self.scaler.update()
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
            self.tokens += self.step_tokens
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
            if self._any(pause is not None) and self.step < self.total_steps:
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
    if tr.is_main:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    if tr.world > 1:
        import torch.distributed as dist
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
