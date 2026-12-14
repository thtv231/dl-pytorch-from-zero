"""Source of repo/experiments/e4_7.ipynb — Experiment 4.7: rung 1 (logistic regression), 5 seeds, CI. Build: py -3.12 repo/_src/e4_7.py"""
from pathlib import Path

from nb import NB
from e_common import SETUP, DATA, SPLIT, TRAINER

n = NB()
n.md("""
# Experiment 4.7: Rung 1 of the accuracy ladder, logistic regression, 5 seeds

**Question.** How accurate is the simplest model on EuroSAT, and how much does that number move from seed to seed? Every later rung of the ladder has to beat this one by more than that movement.

**Setup.** One `Linear(12288, 10)` layer on the full 64x64 tiles (no hidden layer, no downsampling). The course split: 80/10/10 stratified, seed 0, the same one as Chapters 4 and 5 (21,600 train, 2,700 val, 2,700 test tiles). Normalisation statistics from the train tiles only. AdamW, learning rate 1e-3, batch 512, 15 epochs: the rung-1 configuration of `experiments/e01_ladder.py`. Seeds 0 to 4 change the initial weights and the order of the batches; the split never changes.

**What counts as real.** We report the mean test accuracy with a 95 % t-interval over the 5 seeds (`torchwheel.stats.mean_ci`). The test set is opened once per run, after training. In the next experiment (5.7) the difference between two rungs is real only if the interval of the paired difference excludes 0.

**Time.** About 1 minute of training on a Colab T4 (plus 1 to 2 minutes the first time, for the EuroSAT download). The first cell prints which mode runs: on a machine without a CUDA GPU it runs a tiny SMOKE version, with 1 epoch and 2 seeds, only to check the code.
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
print("parameters:", count_params(Logistic()), "= 12288 * 10 + 10")
counts = torch.bincount(Y, minlength=10)
print("chance 10 % | majority-class baseline", pct(float(counts.max() / counts.sum())), "%")
RESULTS = []                                          # one dict per run: this list is what the table below reads
for seed in SEEDS:
    print(f"seed {seed}: ", end="", flush=True)
    tr_, res = train_run(Logistic, seed, X_u8[tr], Y[tr], mean, std, va, name=f"rung1_logistic_s{seed}",
                         log_path=RESULTS_DIR / f"results{TAG}.jsonl")
    test_acc = acc_on(tr_, te, mean, std)             # the test set is touched once, here
    RESULTS.append(dict(rung="r1_logistic", seed=seed, params=res["params"], val_acc=res["final"]["acc"],
                        test_acc=test_acc, seconds=res["seconds"], device=str(DEVICE), torch=torch.__version__, smoke=SMOKE))
    print(f" val {pct(res['final']['acc'])} %  test {pct(test_acc)} %  train time {res['seconds']:.1f} s", flush=True)
""")
n.code("""
print(f"{'seed':>4} {'val acc %':>10} {'test acc %':>11} {'train s':>8}")
for r in RESULTS:
    print(f"{r['seed']:>4} {pct(r['val_acc']):>10} {pct(r['test_acc']):>11} {r['seconds']:>8.1f}")
accs = [r["test_acc"] for r in RESULTS]
ci = mean_ci(accs)
print(f"\\nRung 1, logistic regression: test accuracy {100 * ci['mean']:.2f} % +/- {100 * ci['half']:.2f}  "
      f"95% CI [{100 * ci['lo']:.2f}, {100 * ci['hi']:.2f}]  (n = {ci['n']} seeds, t-interval)")
print(f"spread over seeds (max - min): {100 * (max(accs) - min(accs)):.2f} points | std {100 * statistics.stdev(accs):.2f} points")

(RESULTS_DIR / f"e4_7_rung1{TAG}.json").write_text(json.dumps({"results": RESULTS, "ci": ci}, indent=1))
print("saved", RESULTS_DIR / f"e4_7_rung1{TAG}.json")

above = ci["mean"] - float(counts.max() / counts.sum())
print("\\nVERDICT:", f"a single linear layer reaches {100 * ci['mean']:.1f} % on the test tiles, {100 * above:.1f} points above the majority-class baseline;"
      f" the 95 % interval is +/- {100 * ci['half']:.2f} points over {ci['n']} seeds, so a later rung must gain more than that to count as an improvement."
      + (" (SMOKE mode: 1 epoch on a small subset, not a result.)" if SMOKE else ""))
""")
n.md("""
## What this means

Rung 1 is the floor of the ladder: a model with no hidden layer and no notion of neighbouring pixels. The interval above is the yardstick for everything after it: a rung that gains less than the width of this interval is within seed noise, and a rung whose paired difference excludes 0 has earned its place. Experiment 5.7 does exactly that comparison for rung 2.

The results list, `results/e4_7_rung1.json` and `results/results.jsonl` (one line per run, written by the trainer) hold every number printed here. The test set was used once per run and never for a decision.
""")
n.save(Path(__file__).resolve().parents[1] / "experiments" / "e4_7.ipynb")
print("ok", len(n.cells), "cells")
