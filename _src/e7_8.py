"""Source of repo/experiments/e7_8.ipynb — Experiment 7.8: rung 3, SGD vs AdamW vs Muon on the rung-2 MLP. Build: py -3.12 repo/_src/e7_8.py"""
from pathlib import Path

from nb import NB
from e_common import SETUP, DATA, SPLIT, TRAINER

n = NB()
n.md("""
# Experiment 7.8: Rung 3, SGD vs AdamW vs Muon on the same MLP

**Question.** Rung 2 was an MLP with one hidden layer of 256 units, trained with AdamW. Does the choice of optimizer, once each one has a fairly tuned learning rate, change the test accuracy by more than the seed-to-seed noise?

**Setup.** The same course split as Chapters 4 to 6 (80/10/10 stratified, seed 0; train-only normalisation) and the same model, `MLP(hidden=(256,))`, 3.1 million parameters. Three optimizers, the same schedule for all: linear warmup over the first 5 % of the steps, then cosine decay to 0 (lesson 7.3), 15 epochs, batch 1024, fp16 autocast with a gradient scaler (the T4 has no bf16).

- **SGD + momentum:** momentum 0.9, weight decay 5e-4 (L2).
- **AdamW:** betas (0.9, 0.999), weight decay 0.01.
- **Muon (lesson 7.4):** `torch.optim.Muon` for the 2-D weight matrix of the hidden layer, momentum 0.95, weight decay 0.01; everything else (both biases and the classifier head) goes to AdamW at the AdamW learning rate 3e-3, the usual way Muon is used and what `torchwheel.optim.build_optimizer` does.

**Learning rate, chosen on validation only.** Each optimizer gets 3 candidate learning rates, one run each (seed 100, never used later), judged by validation accuracy. SGD: 0.003, 0.01, 0.03. AdamW: 0.001, 0.003, 0.01. Muon: matrix learning rate 0.005, 0.02, 0.05. The best value on validation is frozen; the test set is not touched during the sweep. A 1-seed sweep is itself noisy, which is why the final comparison is repeated over seeds.

**Final comparison.** 5 seeds (0 to 4) at the chosen learning rate, test accuracy read once per run after training, mean with a 95 % t-interval (`mean_ci`). Two paired differences, AdamW minus SGD and Muon minus AdamW, each with its own interval (`paired_diff_ci`). A difference is real only if its interval excludes 0.

**Time.** About 8 minutes on a Colab T4 (9 sweep runs and 15 final runs; each part prints its elapsed time), plus 1 to 2 minutes the first time for the EuroSAT download. Without a CUDA GPU the first cell switches to a tiny SMOKE version (1 epoch, 2 seeds, 1 learning rate per optimizer) that only checks the code.
""")
n.code(SETUP)
n.code(DATA)
n.code(SPLIT)
n.code("""
EPOCHS = 1 if SMOKE else 15
SEEDS = [0, 1] if SMOKE else [0, 1, 2, 3, 4]
SWEEP_SEED = 100                                       # sweep seed: not one of the final seeds
BATCH, WARMUP = 1024, 0.05
ADAMW_LR = 3e-3                                        # AdamW learning rate, also used for the non-matrix parameters inside Muon
GRID = {"sgd": [0.003, 0.01, 0.03], "adamw": [0.001, 0.003, 0.01], "muon": [0.005, 0.02, 0.05]}   # Muon: matrix lr
if SMOKE:
    GRID = {k: v[1:2] for k, v in GRID.items()}
RESULTS_DIR = NB_DIR / "results"; RESULTS_DIR.mkdir(exist_ok=True)
TAG = "_smoke" if SMOKE else ""                       # smoke runs never overwrite real result files
T_START = time.time()
print("epochs", EPOCHS, "| seeds", SEEDS, "| grid", GRID, "| results go to", RESULTS_DIR)
""")
n.code(TRAINER)
n.code("""
def make_cfg(opt, lr, seed, name):
    \"\"\"One TrainConfig per (optimizer, learning rate). For Muon, `lr` is the matrix learning rate and AdamW handles the rest at ADAMW_LR.\"\"\"
    if opt == "sgd":
        return TrainConfig(name=name, epochs=EPOCHS, opt="momentum", lr=lr, weight_decay=5e-4, warmup_frac=WARMUP, seed=seed, amp=True)
    if opt == "adamw":
        return TrainConfig(name=name, epochs=EPOCHS, opt="adamw", lr=lr, weight_decay=0.01, warmup_frac=WARMUP, seed=seed, amp=True)
    return TrainConfig(name=name, epochs=EPOCHS, opt="muon", lr=ADAMW_LR, muon_lr=lr, weight_decay=0.01, warmup_frac=WARMUP, seed=seed, amp=True)

def run_one(opt, lr, seed, name):
    \"\"\"Seed first, then the model (Ch7 pitfall). Returns the trained trainer and its result dict.\"\"\"
    ld = TensorBatches(X_u8[tr], Y[tr], mean, std, BATCH, shuffle=True, device=DEVICE, seed=seed)
    val = TensorBatches(X_u8[va], Y[va], mean, std, 2048, device=DEVICE)
    seed_everything(seed)
    t_ = DotTrainer(MLP(hidden=(256,)), make_cfg(opt, lr, seed, name), device=DEVICE, log_path=RESULTS_DIR / f"results{TAG}.jsonl")
    return t_, t_.fit(ld, val)

def pct(v):
    return f"{100 * v:.2f}"

print("parameters:", count_params(MLP(hidden=(256,))), "| autocast dtype:", "fp16" if DEVICE.type == "cuda" else "none on CPU (SMOKE)")
""")
n.md("""
## Part 1: learning-rate sweep (validation only)

One run per learning rate, one seed. The pick is the learning rate with the highest validation accuracy; a diverged run (loss not finite) counts as 0.
""")
n.code("""
t0 = time.time()
SWEEP, CHOSEN = [], {}
for opt, lrs in GRID.items():
    for lr in lrs:
        print(f"sweep {opt:6s} lr {lr:g}: ", end="", flush=True)
        _, res = run_one(opt, lr, SWEEP_SEED, f"sweep_{opt}_{lr:g}")
        v = 0.0 if res.get("diverged") else res["final"]["acc"]
        SWEEP.append(dict(opt=opt, lr=lr, val_acc=v, diverged=bool(res.get("diverged")), seconds=res["seconds"]))
        print(f" val {pct(v)} %  ({res['seconds']:.1f} s)", flush=True)
    CHOSEN[opt] = max((s for s in SWEEP if s["opt"] == opt), key=lambda s: s["val_acc"])["lr"]
print("\\nchosen on validation:", CHOSEN)
T_SWEEP = time.time() - t0
print(f"part 1 elapsed: {T_SWEEP:.0f} s")
""")
n.md("""
## Part 2: 5 seeds at the chosen learning rates

Same seeds for the three optimizers, so the per-seed differences are paired. The test set is read once per run, after training.
""")
n.code("""
t0 = time.time()
RESULTS = []
for opt in GRID:
    for seed in SEEDS:
        print(f"{opt} lr {CHOSEN[opt]:g} seed {seed}: ", end="", flush=True)
        tr_, res = run_one(opt, CHOSEN[opt], seed, f"{opt}_s{seed}")
        test_acc = acc_on(tr_, te, mean, std)         # test set: once per run, after training
        RESULTS.append(dict(opt=opt, lr=CHOSEN[opt], seed=seed, params=res["params"], val_acc=res["final"]["acc"],
                            test_acc=test_acc, seconds=res["seconds"], diverged=bool(res.get("diverged")),
                            device=str(DEVICE), torch=torch.__version__, smoke=SMOKE))
        print(f" val {pct(res['final']['acc'])} %  test {pct(test_acc)} %  ({res['seconds']:.1f} s)", flush=True)
T_FINAL = time.time() - t0
print(f"part 2 elapsed: {T_FINAL:.0f} s")
""")
n.md("""
## Part 3: the table, the paired differences, the verdict
""")
n.code("""
by = {o: [x["test_acc"] for x in RESULTS if x["opt"] == o] for o in GRID}
print(f"{'seed':>4} {'SGD test %':>11} {'AdamW test %':>13} {'Muon test %':>12}")
for i, s in enumerate(SEEDS):
    print(f"{s:>4} {pct(by['sgd'][i]):>11} {pct(by['adamw'][i]):>13} {pct(by['muon'][i]):>12}")
print()
CI, rows = {}, []
for o, accs in by.items():
    c = CI[o] = mean_ci(accs)
    secs = statistics.mean(x["seconds"] for x in RESULTS if x["opt"] == o)
    print(f"{o:6s} lr {CHOSEN[o]:<6g} test accuracy {100 * c['mean']:.2f} % +/- {100 * c['half']:.2f}  [{100 * c['lo']:.2f}, {100 * c['hi']:.2f}]   mean train time {secs:.1f} s")

def verdict(name, d):
    if d["lo"] > 0:
        return f"{name} is {100 * d['mean']:+.2f} points (95% CI [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]): real, the interval is entirely above 0."
    if d["hi"] < 0:
        return f"{name} is {100 * d['mean']:+.2f} points (95% CI [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]): real but negative, the interval is entirely below 0."
    return f"{name} is {100 * d['mean']:+.2f} points (95% CI [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]): not distinguishable from 0 with {d['n']} seeds."

DIFFS = {"adamw_minus_sgd": paired_diff_ci(by["sgd"], by["adamw"]),      # paired_diff_ci(a, b) is mean(b - a)
         "muon_minus_adamw": paired_diff_ci(by["adamw"], by["muon"])}
print()
for k, d in DIFFS.items():
    print("VERDICT:", verdict(k.replace("_minus_", " - "), d))
if SMOKE:
    print("(SMOKE mode: 1 epoch on a small subset, not a result.)")

OUT = dict(experiment="7.8", smoke=SMOKE, epochs=EPOCHS, batch=BATCH, warmup_frac=WARMUP, adamw_lr_for_muon_rest=ADAMW_LR,
           sweep_seed=SWEEP_SEED, sweep=SWEEP, chosen_lr=CHOSEN, results=RESULTS,
           mean_ci={o: CI[o] for o in CI}, paired_diff=DIFFS,
           elapsed_seconds=dict(sweep=T_SWEEP, final=T_FINAL, total=time.time() - T_START))
(RESULTS_DIR / f"e7_8{TAG}.json").write_text(json.dumps(OUT, indent=1))
print("\\nsaved", RESULTS_DIR / f"e7_8{TAG}.json", f"| total elapsed {time.time() - T_START:.0f} s")
print(json.dumps(OUT, indent=1))
""")
n.md("""
## What this means

The two verdict lines come straight from the numbers. A difference between optimizers is worth reporting only when its paired interval excludes 0; otherwise the honest statement is that this data, this model and 5 seeds cannot separate them. Remember what was tuned: 3 learning rates per optimizer on one seed, nothing else (no weight-decay or momentum sweep), so a small gap can still come from the tuning budget and not from the optimizer. This table is the rung-3 row of the accuracy ladder; rung 4 changes the model, not the optimizer.
""")
n.save(Path(__file__).resolve().parents[1] / "experiments" / "e7_8.ipynb")
print("ok", len(n.cells), "cells")
