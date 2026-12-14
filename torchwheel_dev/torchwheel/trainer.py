"""The course trainer: the training wheel as code.

data → model → loss → backward → step → measure, with seeds, warmup/cosine,
optional AMP / torch.compile, gradient-norm logging and a results.jsonl log.
"""
from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .device import amp_dtype, pick_device, seed_everything
from .models import count_params
from .optim import build_optimizer, warmup_cosine


@dataclass
class TrainConfig:
    name: str = "run"
    epochs: int = 10
    opt: str = "adamw"
    lr: float = 1e-3
    muon_lr: float | None = None
    weight_decay: float = 0.0
    warmup_frac: float = 0.0
    schedule: str = "cosine"  # "cosine" | "constant"
    label_smoothing: float = 0.0
    seed: int = 0
    amp: bool = False
    compile: bool = False
    grad_clip: float | None = None
    log_grad_norm: bool = False
    early_stop_patience: int | None = None
    tags: dict = field(default_factory=dict)


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(-1) == y).float().mean().item()


class Trainer:
    def __init__(self, model: nn.Module, cfg: TrainConfig, device=None, log_path=None):
        self.cfg = cfg
        self.device = torch.device(device) if device else pick_device()
        self.model = model.to(self.device)
        self.fwd = torch.compile(self.model) if cfg.compile else self.model
        self.log_path = Path(log_path) if log_path else None
        self.history: list[dict] = []
        self.amp = amp_dtype(self.device) if cfg.amp else None
        use_scaler = self.amp == torch.float16 and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    # -- one job each ---------------------------------------------------------------
    def loss_fn(self, logits, y):
        return F.cross_entropy(logits, y, label_smoothing=self.cfg.label_smoothing)

    def _forward(self, x):
        if self.amp is None:
            return self.fwd(x)
        with torch.autocast(self.device.type, dtype=self.amp):
            return self.fwd(x)

    @torch.no_grad()
    def evaluate(self, loader) -> dict:
        self.model.eval()
        tot_loss, tot_acc, n = 0.0, 0.0, 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self._forward(x).float()
            k = len(y)
            tot_loss += F.cross_entropy(logits, y, reduction="sum").item()
            tot_acc += (logits.argmax(-1) == y).sum().item()
            n += k
        return {"loss": tot_loss / n, "acc": tot_acc / n}

    def fit(self, train, val=None) -> dict:
        cfg = self.cfg
        seed_everything(cfg.seed)
        opt = build_optimizer(self.model, cfg.opt, cfg.lr, cfg.weight_decay, muon_lr=cfg.muon_lr)
        steps = cfg.epochs * len(train)
        sched = None
        if cfg.schedule == "cosine":
            sched = warmup_cosine(opt, steps, int(cfg.warmup_frac * steps))
        best, best_state, bad = -1.0, None, 0
        t0 = time.time()
        for ep in range(cfg.epochs):
            self.model.train()
            run_loss, run_n, gnorms = 0.0, 0, []
            for x, y in train:
                x, y = x.to(self.device), y.to(self.device)
                loss = self.loss_fn(self._forward(x).float(), y)
                if not math.isfinite(loss.item()):
                    self._log_epoch(ep, float("nan"), None, gnorms, diverged=True)
                    return self._finish(t0, val, diverged=True)
                opt.zero_grad(set_to_none=True)
                if self.scaler:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(opt)
                else:
                    loss.backward()
                if cfg.grad_clip or cfg.log_grad_norm:
                    gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                        cfg.grad_clip or float("inf"))
                    gnorms.append(gn.item())
                if self.scaler:
                    self.scaler.step(opt)
                    self.scaler.update()
                else:
                    opt.step()
                if sched:
                    sched.step()
                run_loss += loss.item() * len(y)
                run_n += len(y)
            v = self.evaluate(val) if val is not None else None
            self._log_epoch(ep, run_loss / run_n, v, gnorms)
            if v and cfg.early_stop_patience:
                if v["acc"] > best:
                    best, bad = v["acc"], 0
                    best_state = {k: t.detach().clone() for k, t in self.model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= cfg.early_stop_patience:
                        break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self._finish(t0, val)

    # -- measure --------------------------------------------------------------------
    def _log_epoch(self, ep, train_loss, v, gnorms, diverged=False):
        row = {"epoch": ep, "train_loss": train_loss}
        if v:
            row.update(val_loss=v["loss"], val_acc=v["acc"])
        if gnorms:
            row.update(grad_norm_mean=sum(gnorms) / len(gnorms), grad_norm_max=max(gnorms))
        if diverged:
            row["diverged"] = True
        self.history.append(row)

    def _finish(self, t0, val, diverged=False) -> dict:
        res = {
            "config": asdict(self.cfg),
            "model": type(self.model).__name__,
            "params": count_params(self.model),
            "device": str(self.device),
            "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "seconds": round(time.time() - t0, 2),
            "diverged": diverged,
            "history": self.history,
        }
        if val is not None and not diverged:
            res["final"] = self.evaluate(val)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
        return res

    # -- checkpoints (Ch12) ---------------------------------------------------------
    def save(self, path):
        torch.save({"model": self.model.state_dict(), "config": asdict(self.cfg)}, path)

    def load(self, path):
        d = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(d["model"])


def run(make_model, cfg: TrainConfig, train, val=None, device=None, log_path=None) -> dict:
    """Seed FIRST, then build the model, then train. Building the model before seeding
    gives different initial weights per run even with the same cfg.seed (Ch7 pitfall)."""
    seed_everything(cfg.seed)
    return Trainer(make_model(), cfg, device=device, log_path=log_path).fit(train, val)
