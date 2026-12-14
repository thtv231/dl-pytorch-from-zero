"""e01: the accuracy ladder on EuroSAT, every rung × 3 seeds → results/ladder.json

Usage (Colab T4):  python -u experiments/e01_ladder.py --data /content/eurosat --rungs all
Local smoke (CPU, synthetic, no download):  python experiments/e01_ladder.py --smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from torchwheel import TrainConfig, mean_ci, run  # noqa: E402
from torchwheel.data import (TensorBatches, channel_stats, flip_rot90, load_eurosat,  # noqa: E402
                             load_split, save_split, stratified_split)
from torchwheel.device import pick_device  # noqa: E402
from torchwheel.models import build_model  # noqa: E402

# rung → (model name, model kwargs, train config overrides, augment?)
RUNGS = {
    "r1_logistic":   ("logistic", {}, dict(opt="adamw", lr=1e-3, epochs=15), False),
    "r2_mlp":        ("mlp", {}, dict(opt="adamw", lr=1e-3, epochs=15), False),
    "r3_mlp_tuned":  ("mlp", {}, dict(opt="adamw", lr=3e-3, warmup_frac=0.05, epochs=15), False),
    "r3_mlp_muon":   ("mlp", {}, dict(opt="muon", lr=3e-3, muon_lr=0.02, warmup_frac=0.05, epochs=15), False),
    "r3b_mlp_reg":   ("mlp", {"dropout": 0.3, "norm": "layer", "act": "gelu"},
                      dict(opt="adamw", lr=3e-3, weight_decay=0.05, warmup_frac=0.05, epochs=30), True),
    "r4_cnn":        ("cnn", {}, dict(opt="adamw", lr=3e-3, weight_decay=0.05, warmup_frac=0.05, epochs=30), True),
    "r5_resnet":     ("resnet_mini", {}, dict(opt="adamw", lr=3e-3, weight_decay=0.05, warmup_frac=0.05, epochs=30), True),
    "r5_convnext":   ("convnext_mini", {}, dict(opt="adamw", lr=2e-3, weight_decay=0.05, warmup_frac=0.05, epochs=30), True),
    "r5_vit":        ("vit_mini", {}, dict(opt="adamw", lr=1e-3, weight_decay=0.05, warmup_frac=0.1, epochs=60), True),
}
WAVE1 = ["r1_logistic", "r2_mlp"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/content/eurosat")
    ap.add_argument("--cache", default=str(ROOT / "data" / "eurosat_u8.pt"))
    ap.add_argument("--split", default=str(ROOT / "data" / "split_seed0.json"))
    ap.add_argument("--rungs", default="wave1", help="wave1 | all | comma list")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "ladder.json"))
    ap.add_argument("--smoke", action="store_true", help="synthetic data, 1 epoch, CPU")
    a = ap.parse_args()

    if a.smoke:
        g = torch.Generator().manual_seed(0)
        y = torch.randint(0, 10, (400,), generator=g)
        x = torch.randint(0, 255, (400, 3, 64, 64), generator=g, dtype=torch.uint8)
        split = stratified_split(y)
        device = torch.device("cpu")
    else:
        x, y = load_eurosat(a.data, cache=a.cache)
        sp = Path(a.split)
        if sp.exists():
            split = load_split(sp)
        else:
            split = stratified_split(y)
            sp.parent.mkdir(parents=True, exist_ok=True)
            save_split(split, sp)
        device = pick_device()
    print(f"data {tuple(x.shape)} train/val/test {[len(split[k]) for k in ('train','val','test')]} "
          f"device {device} torch {torch.__version__}", flush=True)

    tr_i, va_i = split["train"], split["val"]
    mean, std = channel_stats(x[tr_i])  # train only
    names = WAVE1 if a.rungs == "wave1" else list(RUNGS) if a.rungs == "all" else a.rungs.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    out_path = Path(a.out)
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    log = out_path.with_suffix(".jsonl")

    for name in names:
        model_name, mkw, ckw, aug = RUNGS[name]
        accs, secs, params = [], [], None
        for s in seeds:
            ckw2 = dict(ckw)
            if a.smoke:
                ckw2["epochs"] = 1
                if ckw2.get("opt") == "muon" and not hasattr(torch.optim, "Muon"):
                    print(f"  skip {name}: no torch.optim.Muon in {torch.__version__}")
                    break
            cfg = TrainConfig(name=name, seed=s, amp=a.amp, **ckw2)
            tr = TensorBatches(x[tr_i], y[tr_i], mean, std, a.batch, shuffle=True, device=device,
                               augment=flip_rot90 if aug else None, seed=s)
            va = TensorBatches(x[va_i], y[va_i], mean, std, 1024, device=device)
            t0 = time.time()
            res = run(lambda: build_model(model_name, **mkw), cfg, tr, va, device=device, log_path=log)
            acc = res["final"]["acc"] if not res["diverged"] else float("nan")
            accs.append(acc)
            secs.append(res["seconds"])
            params = res["params"]
            print(f"  {name} seed {s}: val acc {acc:.4f}  {time.time()-t0:.0f}s", flush=True)
        if accs:
            out[name] = {"model": model_name, "params": params, "seeds": seeds[:len(accs)],
                         "val_acc": accs, "val_acc_ci": mean_ci(accs) if len(accs) > 1 else None,
                         "seconds_mean": sum(secs) / len(secs), "torch": torch.__version__,
                         "device": str(device), "smoke": a.smoke}
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out, indent=1))
            ci = out[name]["val_acc_ci"]
            if ci:
                print(f"{name}: {ci['mean']:.4f} ± {ci['half']:.4f}  params {params:,}", flush=True)


if __name__ == "__main__":
    main()
