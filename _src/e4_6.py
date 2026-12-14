"""Source of repo/experiments/e4_6.ipynb — Experiment 4.6: the three leaks measured on trained MLPs. Build: py -3.12 repo/_src/e4_6.py"""
from pathlib import Path

from nb import NB
from e_common import SETUP, DATA, SPLIT, TRAINER

n = NB()
n.md("""
# Experiment 4.6: What do the three leaks cost on a trained network?

**Question.** In Lesson 4.4 we met three ways the test set can quietly help: (a) normalisation statistics computed on all tiles, (b) near-duplicates of test tiles sitting in the training set, (c) choosing a setting by its test score. In 4.6 a memoriser (1-nearest-neighbour) put a number on two of them. Here we measure all three on trained networks, with an interval over seeds for each inflation.

**Setup.** The course split (80/10/10 stratified, seed 0; 21,600 / 2,700 / 2,700 tiles). Model: `MLP(hidden=(256,))`, AdamW, batch 512, 15 epochs; learning rate 1e-3 unless stated. 5 seeds (0 to 4), every leak compared with its clean version on the same seed.
- **(a)** the same training, normalised with the mean/std of all 27,000 tiles instead of the train tiles only.
- **(b)** 270 test tiles (10 %) get a re-saved copy (JPEG quality 85, as in 4.4 and 4.6) added to the training set with the right label. The test set is the same; the copies are in train.
- **(c)** a grid of 5 learning rates. For each seed the test set is cut in two random stratified halves (a new cut per seed): half A plays "the test set" that the tuner uses, half B (1,350 tiles) is a fresh held-out set that no choice ever touches. We choose the learning rate once by A and once by the validation set. For each choice, the *optimism* is the score it reports (on A) minus the score of the same model on B. The leak is the paired difference per seed: optimism of the test-tuned choice minus optimism of the val-tuned choice. Both choices see the same two halves, so the difficulty gap between A and B cancels.

**What counts as real.** The inflation of a leak is the leaky score minus the clean score, per seed, in accuracy points (for (c): test-tuned optimism minus val-tuned optimism). It is real when the 95 % t-interval over the seeds (`mean_ci`, or `paired_diff_ci` for a pair of lists) is entirely above 0. If the interval contains 0, the experiment cannot tell the leak from noise at this size, and the verdict says so.

**Time.** About 40 training runs of a few seconds each: roughly 3 to 4 minutes on a Colab T4, plus the first-time EuroSAT download. Without a CUDA GPU the first cell runs a tiny SMOKE version (100 tiles per class, 1 epoch, 2 seeds) that only checks the code.
""")
n.code(SETUP)
n.code(DATA)
n.code(SPLIT)
n.code("""
EPOCHS = 1 if SMOKE else 15
SEEDS = [0, 1] if SMOKE else [0, 1, 2, 3, 4]
LR_GRID = [3e-4, 1e-3, 3e-3] if SMOKE else [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
BASE_LR = 1e-3                                         # learning rate of the clean baseline; the grid in (c) is trained separately
make_mlp = lambda: MLP(hidden=(256,))
print("epochs", EPOCHS, "| seeds", SEEDS, "| lr grid", LR_GRID)

def inflation(leaky, clean):
    \"\"\"Per-seed leaky - clean, in accuracy points, with its 95% CI (paired by seed).\"\"\"
    d = paired_diff_ci(clean, leaky)
    return {k: (100 * v if k != "n" else v) for k, v in d.items()}

def reading(d):
    if d["lo"] > 0:
        return f"a real inflation: the interval is entirely above 0"
    if d["hi"] < 0:
        return f"a real deflation: the interval is entirely below 0"
    return f"not distinguishable from 0 with {d['n']} seeds: the interval contains 0"
""")
n.code(TRAINER)
n.md("""
## The clean baseline

Train-only statistics, no copies, learning rate 1e-3, for every seed. Leaks (a) and (b) are compared with these runs. The test set is scored once per run.
""")
n.code("""
base = {}                                              # seed -> dict(val, test)
for seed in SEEDS:
    t0 = time.time()
    print(f"clean seed {seed}: ", end="", flush=True)
    tr_, res = train_run(make_mlp, seed, X_u8[tr], Y[tr], mean, std, va, lr=BASE_LR)
    base[seed] = dict(val=res["final"]["acc"], test=acc_on(tr_, te, mean, std))
    print(f" val {pct(base[seed]['val'])} %  test {pct(base[seed]['test'])} %  {time.time() - t0:.1f} s", flush=True)
clean_test = [base[s]["test"] for s in SEEDS]
""")
n.md("""
## (a) Normalisation statistics from all tiles

Same runs, but mean and std come from all 27,000 tiles (train, val and test) instead of the train tiles only. The test tiles are 10 % of the pool, so the statistics move very little (4.4 showed the shift): we expect a small effect, and the interval says whether we can see it.
""")
n.code("""
mean_all, std_all = channel_stats(X_u8)
print("largest mean shift all vs train, in units of std:", round(float(((mean_all - mean).abs() / std).max()), 4))
leak_a = []
for seed in SEEDS:
    t0 = time.time()
    print(f"(a) all-tile stats, seed {seed}: ", end="", flush=True)
    tr_, res = train_run(make_mlp, seed, X_u8[tr], Y[tr], mean_all, std_all, va, lr=BASE_LR)
    leak_a.append(acc_on(tr_, te, mean_all, std_all))
    print(f" test {pct(leak_a[-1])} %  (clean {pct(clean_test[len(leak_a) - 1])} %)  {time.time() - t0:.1f} s", flush=True)
infl_a = inflation(leak_a, clean_test)
print(f"(a) inflation {infl_a['mean']:+.2f} points, 95% CI [{infl_a['lo']:+.2f}, {infl_a['hi']:+.2f}]")
""")
n.md("""
## (b) Near-duplicates: copies of 10 % of the test tiles in the training set

270 test tiles, chosen with a seeded generator, are re-saved as JPEG (quality 85): different bytes, same picture. The copies go into the training set with the true label. We report the accuracy on the whole test set, and separately on the 270 tiles that have a copy and on the other test tiles.
""")
n.code("""
def resave(i, q=85):
    im = Image.fromarray(X_u8[i].permute(1, 2, 0).numpy())
    bio = io.BytesIO(); im.save(bio, "JPEG", quality=q); bio.seek(0)
    return torch.from_numpy(np.array(Image.open(bio).convert("RGB"), dtype=np.uint8)).permute(2, 0, 1).contiguous()

n_dup = round(0.1 * len(te))
dup = te[torch.randperm(len(te), generator=torch.Generator().manual_seed(11))[:n_dup]]
rest = te[~torch.isin(te, dup)]
X_copies = torch.stack([resave(i) for i in dup.tolist()])
print(f"{n_dup} re-saved copies built | mean abs pixel change vs the original: "
      f"{float((X_copies.float() - X_u8[dup].float()).abs().mean()):.2f} of 255")
X_leaky, Y_leaky = torch.cat([X_u8[tr], X_copies]), torch.cat([Y[tr], Y[dup]])
leak_b, leak_b_dup, leak_b_rest = [], [], []
for seed in SEEDS:
    t0 = time.time()
    print(f"(b) copies in train, seed {seed}: ", end="", flush=True)
    tr_, res = train_run(make_mlp, seed, X_leaky, Y_leaky, mean, std, va, lr=BASE_LR)
    leak_b.append(acc_on(tr_, te, mean, std)); leak_b_dup.append(acc_on(tr_, dup, mean, std)); leak_b_rest.append(acc_on(tr_, rest, mean, std))
    print(f" test {pct(leak_b[-1])} %  (clean {pct(clean_test[len(leak_b) - 1])} %)  {time.time() - t0:.1f} s", flush=True)
infl_b = inflation(leak_b, clean_test)
print(f"(b) inflation on the whole test set {infl_b['mean']:+.2f} points, 95% CI [{infl_b['lo']:+.2f}, {infl_b['hi']:+.2f}]")
""")
n.md("""
## (c) Tuning on the test set versus tuning on the validation set

For each seed we cut the test set into halves A and B (a new random stratified cut per seed), train one model per learning rate in the grid and score each on the validation set, on A and on B. "Tune on test" picks the learning rate with the best A score and reports that A score. "Tune on val" picks by the validation score and reports its A score. B, never used for any choice, scores the same two models. Optimism = reported A score minus B score. Tuning on the test set is a leak only if its optimism is larger than the optimism of the val-tuned choice.
""")
n.code("""
HALVES = {}                                            # seed -> (A, B): a new stratified random cut of the test set per seed
for seed in SEEDS:
    g = torch.Generator().manual_seed(100 + seed)
    ha, hb = [], []
    for c in range(10):
        idx = te[Y[te] == c]
        idx = idx[torch.randperm(len(idx), generator=g)]
        ha.append(idx[:len(idx) // 2]); hb.append(idx[len(idx) // 2:])
    HALVES[seed] = (torch.cat(ha), torch.cat(hb))
print("test half A (the 'test set' the tuner sees):", len(HALVES[0][0]), "| fresh held-out half B:", len(HALVES[0][1]))
grid = {}                                              # (seed, lr) -> dict(val, A, B)
for seed in SEEDS:
    A, B = HALVES[seed]
    for lr in LR_GRID:
        t0 = time.time()
        print(f"(c) seed {seed} lr {lr:g}: ", end="", flush=True)
        tr_, res = train_run(make_mlp, seed, X_u8[tr], Y[tr], mean, std, va, lr=lr)
        grid[(seed, lr)] = dict(val=res["final"]["acc"], A=acc_on(tr_, A, mean, std), B=acc_on(tr_, B, mean, std))
        print(f" val {pct(grid[(seed, lr)]['val'])}  A {pct(grid[(seed, lr)]['A'])}  B {pct(grid[(seed, lr)]['B'])}  {time.time() - t0:.1f} s", flush=True)
pick_test = [max(LR_GRID, key=lambda lr: grid[(s, lr)]["A"]) for s in SEEDS]
pick_val = [max(LR_GRID, key=lambda lr: grid[(s, lr)]["val"]) for s in SEEDS]
opt_test = [grid[(s, p)]["A"] - grid[(s, p)]["B"] for s, p in zip(SEEDS, pick_test)]   # optimism of tuning on A: reported A minus fresh B
opt_val = [grid[(s, p)]["A"] - grid[(s, p)]["B"] for s, p in zip(SEEDS, pick_val)]     # optimism of tuning on val (the control)
infl_c = inflation(opt_test, opt_val)                  # paired by seed: test-tuned optimism minus val-tuned optimism
print("lr picked by A  :", pick_test, "\\nlr picked by val:", pick_val)
""")
n.md("## Results")
n.code("""
def ci_str(vals):
    c = mean_ci([100 * v for v in vals]); return f"{c['mean']:6.2f} +/- {c['half']:.2f}"

print(f"{'leak':36s} {'clean / fresh %':>17s} {'leaky / reported %':>20s} {'inflation, points (95% CI)':>34s}")
rows = [("(a) stats from all tiles", clean_test, leak_a, infl_a),
        ("(b) copies of 10% of test in train", clean_test, leak_b, infl_b),
        ("(c) optimism, val-tuned vs test-tuned", opt_val, opt_test, infl_c)]
for name, cl, lk, d in rows:
    print(f"{name:36s} {ci_str(cl):>17s} {ci_str(lk):>20s} {d['mean']:+9.2f}  [{d['lo']:+.2f}, {d['hi']:+.2f}]")
print(f"\\n(b) on the 270 tiles that have a copy: {ci_str(leak_b_dup)} %  | on the other test tiles: {ci_str(leak_b_rest)} %")
print("\\nVERDICT")
for tag, d in [("(a) normalisation on all tiles", infl_a), ("(b) near-duplicates in train", infl_b),
               ("(c) tuning on the test set, rather than on val", infl_c)]:
    print(f"  {tag}: {d['mean']:+.2f} points (95% CI [{d['lo']:+.2f}, {d['hi']:+.2f}]), {reading(d)}.")
big = max([("(a)", infl_a), ("(b)", infl_b), ("(c)", infl_c)], key=lambda t: t[1]["mean"])
print("  (c) reads: with a grid of only", len(LR_GRID), "learning rates, picking the best one by the test score can overfit that score only a little; a larger grid would overfit more.")
print(f"  Largest mean inflation: {big[0]}, {big[1]['mean']:+.2f} points over {len(SEEDS)} seeds." + ("  (SMOKE mode: tiny subset, not a result.)" if SMOKE else ""))
RESULTS_DIR = NB_DIR / "results"; RESULTS_DIR.mkdir(exist_ok=True)
out = RESULTS_DIR / ("e4_6_leaks_smoke.json" if SMOKE else "e4_6_leaks.json")
out.write_text(json.dumps({"seeds": SEEDS, "lr_grid": LR_GRID, "clean": base, "leak_a": leak_a, "leak_b": leak_b,
                           "leak_b_dup": leak_b_dup, "leak_b_rest": leak_b_rest,
                           "grid": {f"{s}|{lr}": v for (s, lr), v in grid.items()},
                           "inflation": {"a": infl_a, "b": infl_b, "c": infl_c},
                           "torch": torch.__version__, "device": str(DEVICE), "smoke": SMOKE}, indent=1))
print("saved", out)
""")
n.md("""
## What this means

Each leak is judged by its own interval, not by one lucky number. A leak whose interval sits above 0 inflates the score you would report; one whose interval contains 0 is too small to see at this size, which does not make the rule optional: normalising with train-only statistics, hashing for near-duplicates before the split, and tuning on the validation set cost nothing and remove the risk.

Two details to keep in mind when you read the table. In (b) the copies are re-saved JPEGs, the kind of near-duplicate an exact-hash check misses; the line under the table separates the 270 tiles that have a copy from the rest, which is where the inflation lives. In (c) both choices are compared on the same halves, so the difference between halves cancels; what is left is the extra optimism of tuning on the test set. With only 5 learning rates it can be small, even indistinguishable from 0: a small grid can overfit the test set only a little, and a larger grid would overfit it more.
""")
n.save(Path(__file__).resolve().parents[1] / "experiments" / "e4_6.ipynb")
print("ok", len(n.cells), "cells")
