"""Source of repo/experiments/e5_7.ipynb — Experiment 5.7: rung 2 (MLP 256), 5 seeds, paired difference vs rung 1. Build: py -3.12 repo/_src/e5_7.py"""
from pathlib import Path

from nb import NB
from e_common import SETUP, DATA, SPLIT, TRAINER

n = NB()
n.md("""
# Experiment 5.7: Rung 2, an MLP with one hidden layer, against rung 1

**Question.** Does one hidden layer of 256 units beat plain logistic regression on EuroSAT by more than the seed-to-seed noise?

**Setup.** The same course split as Chapters 4 and 5 (80/10/10 stratified, seed 0; train-only normalisation), the same AdamW, learning rate 1e-3, batch 512, 15 epochs (the rung-1 and rung-2 configurations of `experiments/e01_ladder.py`), the same seeds 0 to 4. Rung 1 is `Logistic` (122,890 parameters), rung 2 is `MLP(hidden=(256,))` (3.1 million parameters). Rung 1 is retrained here, so this notebook stands alone; it costs under a minute on a T4.

**What counts as real.** Each rung gets a mean test accuracy with a 95 % t-interval over 5 seeds (`mean_ci`). The comparison uses the per-seed difference, rung 2 minus rung 1, with its own interval (`paired_diff_ci`). The gain is real if the lower end of that interval is above 0. Pairing by seed means both rungs share the seed number and so the order of the batches; the models themselves are different.

**Time.** About 2 minutes of training on a Colab T4 (plus 1 to 2 minutes the first time for the EuroSAT download). On a machine without a CUDA GPU the first cell switches to a tiny SMOKE version (1 epoch, 2 seeds) that only checks the code.
""")
n.code(SETUP)
n.code(DATA)
n.code(SPLIT)
n.code("""
EPOCHS = 1 if SMOKE else 15
SEEDS = [0, 1] if SMOKE else [0, 1, 2, 3, 4]
RESULTS_DIR = NB_DIR / "results"; RESULTS_DIR.mkdir(exist_ok=True)
TAG = "_smoke" if SMOKE else ""                       # smoke runs never overwrite real result files
print("epochs", EPOCHS, "| seeds", SEEDS, "| results go to", RESULTS_DIR)
""")
n.code(TRAINER)
n.code("""
RUNGS = {"r1_logistic": Logistic, "r2_mlp": lambda: MLP(hidden=(256,))}
print("parameters:", {k: count_params(f()) for k, f in RUNGS.items()})
RESULTS = []
for rung, make in RUNGS.items():
    for seed in SEEDS:                                # same seeds for both rungs
        print(f"{rung} seed {seed}: ", end="", flush=True)
        tr_, res = train_run(make, seed, X_u8[tr], Y[tr], mean, std, va, name=f"{rung}_s{seed}",
                             log_path=RESULTS_DIR / f"results{TAG}.jsonl")
        test_acc = acc_on(tr_, te, mean, std)         # test set: once per run, after training
        RESULTS.append(dict(rung=rung, seed=seed, params=res["params"], val_acc=res["final"]["acc"],
                            test_acc=test_acc, seconds=res["seconds"], device=str(DEVICE), torch=torch.__version__, smoke=SMOKE))
        print(f" val {pct(res['final']['acc'])} %  test {pct(test_acc)} %  train time {res['seconds']:.1f} s", flush=True)
""")
n.code("""
by = {r: [x["test_acc"] for x in RESULTS if x["rung"] == r] for r in RUNGS}
print(f"{'seed':>4} {'rung 1 test %':>14} {'rung 2 test %':>14} {'rung 2 - rung 1':>16}")
for i, s in enumerate(SEEDS):
    print(f"{s:>4} {pct(by['r1_logistic'][i]):>14} {pct(by['r2_mlp'][i]):>14} {100 * (by['r2_mlp'][i] - by['r1_logistic'][i]):>+15.2f}")
print()
for r, accs in by.items():
    c = mean_ci(accs)
    secs = statistics.mean(x["seconds"] for x in RESULTS if x["rung"] == r)
    print(f"{r:12s} test accuracy {100 * c['mean']:.2f} % +/- {100 * c['half']:.2f}  [{100 * c['lo']:.2f}, {100 * c['hi']:.2f}]   mean train time {secs:.1f} s")
d = paired_diff_ci(by["r1_logistic"], by["r2_mlp"])
print(f"paired difference, rung 2 - rung 1: {100 * d['mean']:+.2f} points, 95% CI [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]  (n = {d['n']} paired seeds)")

(RESULTS_DIR / f"e5_7_rungs{TAG}.json").write_text(json.dumps({"results": RESULTS, "paired_diff": d}, indent=1))
print("saved", RESULTS_DIR / f"e5_7_rungs{TAG}.json")

if d["lo"] > 0:
    reading = f"real: the interval of the paired difference is entirely above 0"
elif d["hi"] < 0:
    reading = f"real but negative: rung 2 is worse, the interval is entirely below 0"
else:
    reading = f"not distinguishable from 0 with {d['n']} seeds: the interval contains 0"
print("\\nVERDICT:", f"rung 2 minus rung 1 is {100 * d['mean']:+.2f} points (95% CI [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]); the difference is {reading}."
      + (" (SMOKE mode: 1 epoch on a small subset, not a result.)" if SMOKE else ""))
""")
n.md("""
## What this means

The verdict line above comes straight from the numbers, so read it as the answer: either one hidden layer buys a gain that survives the seed noise, or the data cannot tell the two rungs apart yet. A gain is only worth reporting with its interval, and the interval of a *difference* is the honest one, because the seeds are shared.

Both models still flatten the tile into 12,288 numbers and ignore which pixels are neighbours. The next rungs of the ladder add that structure (convolutions), and each one will be judged by this same paired interval.
""")
n.save(Path(__file__).resolve().parents[1] / "experiments" / "e5_7.ipynb")
print("ok", len(n.cells), "cells")
