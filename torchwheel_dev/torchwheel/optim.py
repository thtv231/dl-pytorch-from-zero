"""Optimizers and learning-rate schedules used in the course (Ch7).

Muon only updates 2-D weight matrices; everything else (biases, norms,
embeddings, the classifier head, conv kernels) goes to AdamW, which is the
usual way Muon is used in practice.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def split_params_for_muon(model: nn.Module):
    """Return (matrix params for Muon, other params for AdamW)."""
    head = _head_params(model)
    muon, other = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_matrix = p.ndim == 2 and "embed" not in name and id(p) not in head
        (muon if is_matrix else other).append(p)
    return muon, other


def _head_params(model: nn.Module) -> set[int]:
    head = getattr(model, "head", None)
    return {id(p) for p in head.parameters()} if isinstance(head, nn.Module) else set()


class Combined(torch.optim.Optimizer):
    """Steps several optimizers as one (Muon for matrices + AdamW for the rest)."""

    def __init__(self, optimizers):
        self.optimizers = [o for o in optimizers if o is not None]
        params = [p for o in self.optimizers for g in o.param_groups for p in g["params"]]
        super().__init__([{"params": params}], {})
        # schedulers must see every real group so they scale all LRs
        self.param_groups = [g for o in self.optimizers for g in o.param_groups]

    def step(self, closure=None):  # noqa: D401
        for o in self.optimizers:
            o.step()

    def zero_grad(self, set_to_none: bool = True):
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"parts": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state):
        for o, s in zip(self.optimizers, state["parts"]):
            o.load_state_dict(s)


def build_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float = 0.0,
                    momentum: float = 0.9, muon_lr: float | None = None):
    name = name.lower()
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.0, weight_decay=weight_decay)
    if name == "momentum":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "muon":
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError(f"torch {torch.__version__} has no torch.optim.Muon (course pins 2.15)")
        mats, rest = split_params_for_muon(model)
        muon = torch.optim.Muon(mats, lr=muon_lr or lr, weight_decay=weight_decay) if mats else None
        adamw = torch.optim.AdamW(rest, lr=lr, weight_decay=weight_decay) if rest else None
        return Combined([muon, adamw])
    raise ValueError(f"unknown optimizer {name!r}")


def warmup_cosine(optimizer, total_steps: int, warmup_steps: int = 0, min_ratio: float = 0.0):
    """Linear warmup to the base LR, then cosine decay to min_ratio × base."""

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        t = min(max(t, 0.0), 1.0)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def lr_range_test(make_model, loader, loss_fn, device, lr_min=1e-6, lr_max=1.0, steps=100,
                  opt_name="adamw"):
    """Exponentially raise the LR each batch; return [(lr, smoothed loss)]."""
    model = make_model().to(device)
    opt = build_optimizer(model, opt_name, lr_min)
    gamma = (lr_max / lr_min) ** (1 / max(1, steps - 1))
    out, avg, it = [], None, iter(loader)
    for i in range(steps):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        lr = lr_min * gamma**i
        for g in opt.param_groups:
            g["lr"] = lr
        loss = loss_fn(model(x.to(device)), y.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        v = loss.item()
        avg = v if avg is None else 0.9 * avg + 0.1 * v
        out.append((lr, avg))
        if not math.isfinite(v) or (len(out) > 10 and avg > 4 * min(a for _, a in out)):
            break
    return out
