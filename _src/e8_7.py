"""Source of repo/experiments/e8_7.ipynb — Experiment 8.7: ablation of each regulariser alone and together. Build: py -3.12 repo/_src/e8_7.py"""
from pathlib import Path

from nb import NB
from e_common import SETUP, DATA, SPLIT, TRAINER

n = NB()
n.md("""
# Experiment 8.7: Ablation, each regulariser alone and together

**Question.** Chapter 8 gave four ways to fight overfitting: weight decay, dropout, augmentation and early stopping. On EuroSAT, which of them gain test accuracy by more than the seed-to-seed noise, which only shrink the train-validation gap, and do they add up when used together?

**Model.** The rung-2 MLP, `MLP(hidden=(256,))` (3.1 million parameters), the same network as Experiment 5.7 and the running example of the Chapter 8 lessons (8.4 used a one-hidden-layer MLP on EuroSAT). It has no convolutional structure, so it memorises the 21,600 training tiles easily, which makes it the right place to see regularisers work. Same split as Chapters 4 to 7 (80/10/10 stratified, seed 0, train-only normalisation), AdamW with cosine decay, batch 512, learning rate 1e-3, 25 epochs for every condition.

**Six conditions.**
- `none`: no regulariser (weight decay 0, no dropout, no augmentation, last epoch kept).
- `decay`: AdamW weight decay 1.0 (the decoupled decay of lesson 8.2: each step multiplies the weights by 1 - lr x 1.0).
- `dropout`: `nn.Dropout(0.3)` after the hidden activation (lesson 8.2).
- `augment`: a random horizontal flip and a random rotation by 0, 90, 180 or 270 degrees, drawn per tile and per epoch, on the GPU (`torchwheel.data.flip_rot90`, the 8 symmetries of lesson 8.4; satellite tiles have no up).
- `early_stop`: evaluate on the validation tiles after every epoch, stop after 3 epochs without a new best, and keep the best weights (lesson 8.5).
- `all`: the four together.

**Measures.** Test accuracy once per run, after training, with the mean and the 95 % t-interval over the seeds. The overfitting measure is the gap at the end: accuracy on the (un-augmented) training tiles minus accuracy on the validation tiles, in points. The comparison with `none` uses the per-seed paired difference with its own interval (seeds share the batch order); a regulariser is *real* only if that interval excludes 0.

**Time.** The data stay on the GPU as uint8, augmentation runs on the GPU, the forward pass uses fp16 autocast. Budget: at most 12 minutes of training on a Colab T4 (the loop stops adding seeds past 10 minutes, but never below 3 seeds). On a machine without a CUDA GPU the first cell switches to a tiny SMOKE version that only checks the code.
""")
n.code(SETUP)
n.code(DATA)
n.code(SPLIT)
n.code("""
EPOCHS = 3 if SMOKE else 25
SEEDS = [0, 1] if SMOKE else [0, 1, 2, 3, 4]          # the loop may stop after 3 seeds if the time budget is gone
MIN_SEEDS, BUDGET_S = (2, 1e9) if SMOKE else (3, 600) # stop starting a new seed past 10 minutes (but keep at least 3)
BATCH, LR, WD, P_DROP, PATIENCE = 512, 1e-3, 1.0, 0.3, 3
RESULTS_DIR = NB_DIR / "results"; RESULTS_DIR.mkdir(exist_ok=True)
TAG = "_smoke" if SMOKE else ""                       # smoke runs never overwrite real result files
print("epochs", EPOCHS, "| seeds", SEEDS, "| batch", BATCH, "| lr", LR, "| weight decay", WD, "| dropout", P_DROP, "| patience", PATIENCE)
""")
n.code(TRAINER)
n.code("""
from torchwheel.data import flip_rot90

# condition -> (weight decay, dropout, augmentation, early-stopping patience)
CONDITIONS = {
    "none":       dict(wd=0.0, p=0.0,    aug=False, pat=None),
    "decay":      dict(wd=WD,  p=0.0,    aug=False, pat=None),
    "dropout":    dict(wd=0.0, p=P_DROP, aug=False, pat=None),
    "augment":    dict(wd=0.0, p=0.0,    aug=True,  pat=None),
    "early_stop": dict(wd=0.0, p=0.0,    aug=False, pat=PATIENCE),
    "all":        dict(wd=WD,  p=P_DROP, aug=True,  pat=PATIENCE),
}

def run_condition(cond, seed):
    \"\"\"One run of one condition: uint8 data on the device, GPU augmentation, fp16 autocast. Returns a result dict.\"\"\"
    c = CONDITIONS[cond]
    ld = TensorBatches(X_u8[tr], Y[tr], mean, std, BATCH, shuffle=True, device=DEVICE, seed=seed,
                       augment=flip_rot90 if c["aug"] else None)
    val = TensorBatches(X_u8[va], Y[va], mean, std, 1024, device=DEVICE)
    cfg = TrainConfig(name=f"{cond}_s{seed}", epochs=EPOCHS, opt="adamw", lr=LR, weight_decay=c["wd"], seed=seed,
                      amp=DEVICE.type == "cuda", early_stop_patience=c["pat"])
    seed_everything(seed)                                      # seed first, then the model (Ch7 pitfall)
    t = DotTrainer(MLP(hidden=(256,), dropout=c["p"]), cfg, device=DEVICE, log_path=RESULTS_DIR / f"results{TAG}.jsonl")
    res = t.fit(ld, val)
    train_acc = acc_on_x(t, tr)                                # train tiles, no augmentation, eval mode
    val_acc = res["final"]["acc"]
    test_acc = acc_on(t, te, mean, std)                        # the test set is touched once, here
    return dict(cond=cond, seed=seed, params=res["params"], epochs_run=len(res["history"]), train_acc=train_acc, val_acc=val_acc,
                gap=train_acc - val_acc, test_acc=test_acc, seconds=res["seconds"], device=str(DEVICE), torch=torch.__version__, smoke=SMOKE)

def acc_on_x(trainer, idx):
    ld = TensorBatches(X_u8[idx], Y[idx], mean, std, 1024, device=DEVICE)
    return trainer.evaluate(ld)["acc"]

print("parameters:", count_params(MLP(hidden=(256,))), "| dropout adds none")
""")
n.code("""
RESULTS, T0 = [], time.time()
for seed in SEEDS:                                    # seed outermost: every finished seed holds all 6 conditions (clean pairing)
    if len(set(r["seed"] for r in RESULTS)) >= MIN_SEEDS and time.time() - T0 > BUDGET_S:
        print(f"time budget used ({time.time() - T0:.0f} s): stopping after {len(set(r['seed'] for r in RESULTS))} seeds"); break
    for cond in CONDITIONS:
        t1 = time.time()
        print(f"seed {seed} {cond:11s}: ", end="", flush=True)
        r = run_condition(cond, seed)
        RESULTS.append(r)
        print(f" ep {r['epochs_run']:2d}  train {pct(r['train_acc'])}  val {pct(r['val_acc'])}  test {pct(r['test_acc'])}  gap {100 * r['gap']:+.2f}"
              f"  [{time.time() - t1:.1f} s | total {time.time() - T0:.0f} s]", flush=True)
USED = sorted(set(r["seed"] for r in RESULTS))
print("total elapsed", round(time.time() - T0), "s for", len(USED), "seeds x", len(CONDITIONS), "conditions")
""")
n.code("""
def col(cond, key):
    return [r[key] for r in sorted(RESULTS, key=lambda r: r["seed"]) if r["cond"] == cond]

SUMMARY = {}
print(f"{'condition':11s} {'test acc % (mean +/- 95% CI)':>30s} {'gap pts (train - val)':>22s} {'diff vs none, pts [95% CI]':>32s}  verdict")
for cond in CONDITIONS:
    c, g = mean_ci(col(cond, "test_acc")), mean_ci(col(cond, "gap"))
    d = paired_diff_ci(col("none", "test_acc"), col(cond, "test_acc"))
    real = "reference" if cond == "none" else ("REAL gain" if d["lo"] > 0 else "REAL loss" if d["hi"] < 0 else "not distinguishable from 0")
    SUMMARY[cond] = dict(test=c, gap=g, diff_vs_none=d, verdict=real, mean_epochs=statistics.mean(col(cond, "epochs_run")),
                         mean_seconds=statistics.mean(col(cond, "seconds")))
    print(f"{cond:11s} {100 * c['mean']:>14.2f} +/- {100 * c['half']:>5.2f}     {100 * g['mean']:>10.2f} +/- {100 * g['half']:>5.2f}"
          f"     {100 * d['mean']:>+8.2f} [{100 * d['lo']:>+6.2f}, {100 * d['hi']:>+6.2f}]  {real}")
print(f"\\n(n = {len(USED)} seeds, paired by seed; epochs run, mean per condition:",
      {k: round(v["mean_epochs"], 1) for k, v in SUMMARY.items()}, ")")

OUT = {"experiment": "8.7", "model": "MLP(hidden=(256,))", "epochs": EPOCHS, "batch": BATCH, "lr": LR, "weight_decay": WD, "dropout": P_DROP,
       "patience": PATIENCE, "seeds": USED, "summary": SUMMARY, "results": RESULTS, "smoke": SMOKE,
       "total_seconds": round(time.time() - T0, 1)}
(RESULTS_DIR / f"e8_7{TAG}.json").write_text(json.dumps(OUT, indent=1))
print("saved", RESULTS_DIR / f"e8_7{TAG}.json")

best = max((k for k in CONDITIONS), key=lambda k: SUMMARY[k]["test"]["mean"])
real_gains = [k for k in CONDITIONS if SUMMARY[k]["verdict"] == "REAL gain"]
print("\\nVERDICT:", f"best mean test accuracy: {best} ({100 * SUMMARY[best]['test']['mean']:.2f} %). Gains vs none whose interval excludes 0: {real_gains or 'none'}."
      f" Gap train - val: none {100 * SUMMARY['none']['gap']['mean']:.1f} points, all {100 * SUMMARY['all']['gap']['mean']:.1f} points."
      + (" (SMOKE mode: tiny subset, not a result.)" if SMOKE else ""))
print("\\nJSON:", json.dumps({k: {"test_mean": v["test"]["mean"], "test_half": v["test"]["half"], "gap_mean": v["gap"]["mean"],
                               "diff_lo": v["diff_vs_none"]["lo"], "diff_hi": v["diff_vs_none"]["hi"], "verdict": v["verdict"]} for k, v in SUMMARY.items()}))
""")
n.md("""
## What this means

Read the table from the right: the verdict column says which regulariser survives the paired interval, and the gap column says how much each one reduces memorisation. A method can shrink the gap without raising test accuracy (it only changed *how* the model fits), and two methods that each help may help less together than the sum of the parts. Use the interval of the difference, not the ranking of the means, to decide what goes into the recipe.
""")
n.save(Path(__file__).resolve().parents[1] / "experiments" / "e8_7.ipynb")
print("ok", len(n.cells), "cells")
