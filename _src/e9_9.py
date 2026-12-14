"""Source of repo/experiments/e9_9.ipynb — Experiment 9.9: rungs 4-5 (SmallCNN, ResNetMini vs ConvNeXtMini) + ViTMini comparison row. Build: py -3.12 repo/_src/e9_9.py"""
from pathlib import Path

from nb import NB
from e_common import SETUP, DATA, SPLIT

n = NB()
n.md("""
# Experiment 9.9: Rungs 4 and 5, the CNN, then ResNet-mini against ConvNeXt-mini (and ViT-mini on the side)

**Question.** On EuroSAT, does a residual network beat a plain CNN, does the modern ConvNeXt-style block beat the residual network, and where does a small Vision Transformer land next to them? Each step counts only if the interval of the paired difference excludes 0.

**Models** (all from `torchwheel.models`, default configs): rung 4 `SmallCNN` (288,746 parameters: conv-BN-ReLU twice + max-pool, three stages 64 -> 32 -> 16 -> 8, widths 32/64/128), rung 5a `ResNetMini` (696,618: stem + 3 stages x 2 basic blocks with shortcuts, stride-2 between stages), rung 5b `ConvNeXtMini` (412,970: stride-2 patchify stem, 7x7 depthwise conv, LayerNorm, 1x1 expand x4, GELU, 1x1 project, 2 blocks per stage). The unnumbered comparison row for lesson 10.8 is `ViTMini` (patch 16 -> 16 tokens + [CLS], d = 128, depth 4, 4 heads).

**One recipe for all four models, no per-model tuning.**
- Split: the course split (80/10/10 stratified, seed 0; 21,600 / 2,700 / 2,700 tiles), train-only normalisation.
- Optimiser: AdamW, learning rate 1e-3, **weight decay 0.05** (the Chapter 8 regulariser), batch 256, linear warmup over the first 5 % of the steps then cosine decay to 0.
- **Augmentation** (Chapter 8): random horizontal flip plus a random rotation by a multiple of 90 degrees, per tile (`flip_rot90`); a satellite tile has no "up", so the label survives.
- Mixed precision: fp16 autocast with a GradScaler; the tiles live on the GPU as uint8 and are normalised on the GPU.
- Seeds: 0 to 4, the same for every model. Seed first, then the model (Chapter 7 pitfall).
- The test set is opened once per run, after training. Epochs are fixed at 13 for all four models, by design, so every GPU runs the same experiment; a pilot epoch only prints a time estimate.

**What counts as real.** Mean test accuracy per model with a 95 % t-interval over seeds (`mean_ci`); paired differences by seed (`paired_diff_ci`): ResNet - CNN, ConvNeXt - ResNet, ViT - ConvNeXt. A difference is real only if its interval excludes 0. We also report parameters and seconds per epoch.

**Time.** About 30 minutes of training on a Colab T4 (13 epochs x 5 seeds x 4 models; the ResNet alone takes about 14 of them), plus the first EuroSAT download. The epochs and seeds do not depend on the GPU speed; a slower GPU only takes longer. Off a CUDA GPU the first cell switches to a tiny SMOKE version (1 epoch, 2 seeds, 1,000 tiles) that only checks the code.
""")
n.code(SETUP)
n.code("""
from torchwheel.models import SmallCNN, ResNetMini, ConvNeXtMini, ViTMini
from torchwheel.data import flip_rot90
""")
n.code(DATA)
n.code(SPLIT)
n.code("""
T_ALL0 = time.time()
LR, WD, WARMUP, BATCH = 1e-3, 0.05, 0.05, 256
RESULTS_DIR = NB_DIR / "results"; RESULTS_DIR.mkdir(exist_ok=True)
TAG = "_smoke" if SMOKE else ""                       # smoke runs never overwrite real result files
MODELS = {"cnn": SmallCNN, "resnet": ResNetMini, "convnext": ConvNeXtMini, "vit": ViTMini}
NAMES = {"cnn": "rung 4  SmallCNN", "resnet": "rung 5a ResNetMini", "convnext": "rung 5b ConvNeXtMini", "vit": "compare ViTMini"}
print("parameters:", {k: count_params(f()) for k, f in MODELS.items()})
""")
n.code('''
class AmpTrainer(Trainer):
    """The course Trainer, forced to fp16 autocast + GradScaler on CUDA (a T4 has no fast bf16), plus one dot per epoch."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.device.type == "cuda":
            self.amp, self.scaler = torch.float16, torch.amp.GradScaler("cuda")
    def _log_epoch(self, ep, train_loss, v, gnorms, diverged=False):
        super()._log_epoch(ep, train_loss, v, gnorms, diverged)
        print(".", end="", flush=True)

def train_run(model_fn, seed, epochs, name="run", log_path=None):
    """One run: uint8 tiles on the device, flip+rot90 augmentation, AdamW + warmup/cosine, fp16. Seed first, then the model."""
    ld = TensorBatches(X_u8[tr], Y[tr], mean, std, BATCH, shuffle=True, device=DEVICE, augment=flip_rot90, seed=seed, drop_last=True)
    val = TensorBatches(X_u8[va], Y[va], mean, std, 1024, device=DEVICE)
    cfg = TrainConfig(name=name, epochs=epochs, opt="adamw", lr=LR, weight_decay=WD, warmup_frac=WARMUP,
                      schedule="cosine", seed=seed, amp=DEVICE.type == "cuda")
    seed_everything(seed)
    tr_ = AmpTrainer(model_fn(), cfg, device=DEVICE, log_path=log_path)
    return tr_, tr_.fit(ld, val)

def acc_on(trainer, idx):
    """Accuracy on the tiles `idx` (the test set is touched once per run, here)."""
    return trainer.evaluate(TensorBatches(X_u8[idx], Y[idx], mean, std, 1024, device=DEVICE))["acc"]

def pct(v):
    return f"{100 * v:.2f}"
''')
n.code("""
# Fixed by design: 13 epochs x 5 seeds, so every T4 reproduces the same experiment. One pilot epoch of each model only prints a time estimate.
if SMOKE:
    EPOCHS, SEEDS = 1, [0, 1]
else:
    EPOCHS, SEEDS = 13, [0, 1, 2, 3, 4]
    _ = train_run(SmallCNN, 99, 1, name="warmup")                      # CUDA / cuDNN start-up, not timed
    SEC_PER_EPOCH = {}
    for k, f in MODELS.items():
        _, r = train_run(f, 99, 1, name=f"pilot_{k}")
        SEC_PER_EPOCH[k] = r["seconds"]
        print(f" pilot {k:9s} {r['seconds']:.1f} s per epoch")
    s_all = sum(SEC_PER_EPOCH.values())
    print(f"expected: {EPOCHS} epochs x {len(SEEDS)} seeds x {s_all:.1f} s = {EPOCHS * len(SEEDS) * s_all / 60:.1f} min of training on this GPU")
print("epochs", EPOCHS, "| seeds", SEEDS, "| lr", LR, "| weight decay", WD, "| batch", BATCH, "| warmup", WARMUP)
""")
n.code("""
RESULTS = []
for key, make in MODELS.items():
    t_model = time.time()
    for seed in SEEDS:                                                  # same seeds for every model
        print(f"{key} seed {seed}: ", end="", flush=True)
        tr_, res = train_run(make, seed, EPOCHS, name=f"{key}_s{seed}", log_path=RESULTS_DIR / f"results{TAG}.jsonl")
        test_acc = acc_on(tr_, te)
        RESULTS.append(dict(model=key, seed=seed, params=res["params"], val_acc=res["final"]["acc"], test_acc=test_acc,
                            seconds=res["seconds"], sec_per_epoch=res["seconds"] / EPOCHS, epochs=EPOCHS,
                            device=str(DEVICE), torch=torch.__version__, smoke=SMOKE))
        print(f" val {pct(res['final']['acc'])} %  test {pct(test_acc)} %  {res['seconds']:.1f} s", flush=True)
    print(f"== {NAMES[key]} done in {time.time() - t_model:.0f} s (total elapsed {(time.time() - T_ALL0) / 60:.1f} min)\\n", flush=True)
""")
n.code("""
by = {k: [x["test_acc"] for x in RESULTS if x["model"] == k] for k in MODELS}
SUMMARY = {}
print(f"{'model':22s} {'params':>9} {'s/epoch':>8} {'test accuracy %':>16} {'95% CI':>18}")
for k in MODELS:
    c = mean_ci(by[k])
    spe = statistics.mean(x["sec_per_epoch"] for x in RESULTS if x["model"] == k)
    p = next(x["params"] for x in RESULTS if x["model"] == k)
    SUMMARY[k] = dict(params=p, sec_per_epoch=spe, **c)
    print(f"{NAMES[k]:22s} {p:>9,} {spe:>8.2f} {100 * c['mean']:>9.2f} +/- {100 * c['half']:.2f}  [{100 * c['lo']:.2f}, {100 * c['hi']:.2f}]")
PAIRS = [("resnet", "cnn", "ResNet - CNN"), ("convnext", "resnet", "ConvNeXt - ResNet"), ("vit", "convnext", "ViT - ConvNeXt")]
DIFFS = {}
print()
for a, b, label in PAIRS:
    d = paired_diff_ci(by[b], by[a])                                    # mean(a - b), paired by seed
    verdict = "REAL (CI above 0)" if d["lo"] > 0 else "REAL, negative (CI below 0)" if d["hi"] < 0 else "not distinguishable from 0"
    DIFFS[label] = dict(d, verdict=verdict)
    print(f"{label:18s} {100 * d['mean']:+.2f} points, 95% CI [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}] (n = {d['n']})  -> {verdict}")
OUT = dict(epochs=EPOCHS, seeds=SEEDS, lr=LR, weight_decay=WD, batch=BATCH, warmup_frac=WARMUP, augment="flip+rot90", amp="fp16+GradScaler",
           smoke=SMOKE, total_minutes=(time.time() - T_ALL0) / 60, summary=SUMMARY, paired_diffs=DIFFS, results=RESULTS)
path = RESULTS_DIR / ("e9_9_smoke.json" if SMOKE else "e9_9.json")
path.write_text(json.dumps(OUT, indent=1))
print("\\nsaved", path, "| total", f"{OUT['total_minutes']:.1f} min")
print(json.dumps({k: OUT[k] for k in ("epochs", "seeds", "summary", "paired_diffs")}, indent=1))
print("\\nVERDICT:", "; ".join(f"{k}: {v['mean'] * 100:+.2f} pts ({v['verdict']})" for k, v in DIFFS.items())
      + (" (SMOKE mode: 1 epoch on a small subset, not a result.)" if SMOKE else ""))
""")
n.md("""
## What this means

Read the VERDICT line first: each paired difference is real only when its interval excludes 0. A gain that is real here is real for this dataset, this split and this recipe (same learning rate, weight decay and augmentation for all four models); a model that needs its own learning rate could rank differently. The parameter and seconds-per-epoch columns say what each point of accuracy costs. The ViT-mini row is the comparison for lesson 10.8, not a ladder rung; rung 6 (a pretrained backbone) comes in Chapter 11.
""")
n.save(Path(__file__).resolve().parents[1] / "experiments" / "e9_9.ipynb")
print("ok", len(n.cells), "cells")
