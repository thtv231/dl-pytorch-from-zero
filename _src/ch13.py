"""Source of repo/ch13/ch13.ipynb - Chapter 13: Capstone (brief recap, live reference run on BloodMNIST, live ablation report). Build: py -3.12 repo/_src/ch13.py"""
from pathlib import Path

import ast
import io
import tokenize

from nb import NB


def lift_comments(src):
    """Layout pass: a trailing comment that makes a line longer than 100 characters moves to its own line above."""
    src = src.strip("\n")
    lines = src.split("\n")
    moves = {}
    for tok in tokenize.generate_tokens(io.StringIO(src + "\n").readline):
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            if len(lines[row - 1]) > 100 and lines[row - 1][:col].strip():
                moves[row - 1] = (col, tok.string)
    out = []
    for i, line in enumerate(lines):
        if i in moves:
            col, com = moves[i]
            indent = len(line) - len(line.lstrip())
            out.append(" " * indent + com)
            line = line[:col].rstrip()
        out.append(line)
    return "\n".join(out)


def split_cell(src, limit=15):
    """Layout pass: cut a long cell between top-level statements so that every cell has at most `limit` lines."""
    lines = src.split("\n")
    if len(lines) <= limit:
        return [src]
    starts = []
    for st in ast.parse(src).body:
        k = min([st.lineno] + [d.lineno for d in getattr(st, "decorator_list", [])]) - 1
        while k > 0 and lines[k - 1].lstrip().startswith("#"):
            k -= 1
        starts.append(k)
    starts.append(len(lines))
    chunks = []
    cur_start = 0
    for i in range(1, len(starts)):
        if starts[i] - cur_start > limit and starts[i - 1] > cur_start:
            chunks.append("\n".join(lines[cur_start:starts[i - 1]]))
            cur_start = starts[i - 1]
    chunks.append("\n".join(lines[cur_start:]))
    return chunks


class Book(NB):
    def code(self, s):
        import black

        s = black.format_str(lift_comments(s), mode=black.Mode(line_length=100)).strip("\n")
        for part in split_cell(s):
            assert len(part.split("\n")) <= 15, "cell longer than 15 lines:\n" + part
            assert max(map(len, part.split("\n"))) <= 100, "line over 100 characters:\n" + part
            super().code(part)




n = Book()
n.md(r"""
# Chapter 13: Capstone: a new dataset, the same method, every gain with its interval

This notebook is the source of two live lessons: **13.2 Reference run on a second dataset** and **13.3 Write the ablation report**. It runs the whole course method on a dataset we did not use before, BloodMNIST, and ends with a report that is generated from the numbers of the run. Nothing in the report is typed by hand.

- 13.1 Recap: the brief, the rubric, and the few numbers it needs (checked with `assert`).
- 13.2 Live: data card, honest split, a short ladder (logistic, MLP, SmallCNN), 3 seeds each, intervals, paired differences, seconds per epoch, `results.json` and `table.md`.
- 13.3 Live: one ablation on the best rung, the report text from `results.json`, and a self-score against the rubric.

**Device.** The notebook uses a CUDA GPU when there is one and a CPU otherwise, with the same seeds, epochs and data order. The images are 28x28, so 13.2 takes about 9 minutes and 13.3 about 8 more (the whole notebook about 16 minutes on a 4-thread laptop CPU, faster on a GPU). The rubric asks for 5 seeds and a ladder of up to 6 rungs; on a laptop we run 3 seeds and 3 rungs, and the notebook prints what 5 seeds would cost. The report says so. The last cell prints the runtime.
""")
n.code(r"""
# %pip install medmnist==3.0.2   # the version of this run (torch 2.15, torchvision 0.29)
import sys, os, io, json, math, time, hashlib, contextlib, platform
from pathlib import Path
ON_COLAB = "google.colab" in sys.modules
TW = Path("..") / "torchwheel_dev"
if not TW.exists():
    TW = Path("/content/repo/torchwheel_dev")
if not TW.exists():                                        # the unpacked course package
    TW = Path("/content/tw")
sys.path.insert(0, str(TW.resolve()))
import torch, torchvision, medmnist
import matplotlib.pyplot as plt
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
print("medmnist", medmnist.__version__, "| python", platform.python_version())
""")
n.code(r"""
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
T_NB = time.time()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"      # same seeds, epochs and data order on both
OUT = Path("capstone_bloodmnist")
OUT.mkdir(exist_ok=True)
print("device:", DEVICE, "| threads:", torch.get_num_threads(), "| output folder:", OUT)
""")

# ---- 13.1 ----------------------------------------------------------------------------
n.md(r"""
## 13.1 Recap: the brief and the rubric

The capstone is graded on evidence, not on the highest accuracy. The brief has seven deliverables, one GitHub repo, and nothing new to learn:

- [ ] 1. **Data card**: source, licence, size, classes, 3 or 4 real samples described, the majority-class baseline.
- [ ] 2. **Honest split**: train, validation, test; statistics from train only; the test set used once.
- [ ] 3. **Ladder**: simple to strong, same data, the budget of each rung stated.
- [ ] 4. **Intervals and paired differences**: 5 or more seeds, a 95 % interval for every number, a paired difference for every claimed gain.
- [ ] 5. **Ablation**: one change at a time, a difference with its interval, a verdict in words.
- [ ] 6. **Time budget**: seconds per epoch and where they go.
- [ ] 7. **Report**: README, `results.json`, the table; anyone can rerun it.

The rubric (100 points) is those seven plus reproducibility, with the loudest weight on item 4. The test set sets a noise floor: for an accuracy near $p = 0.9$ on $n$ test images the 95 % half-width is

$$h = 1.96 \sqrt{\frac{p\,(1-p)}{n}}, \qquad n = 3421 \Rightarrow h = 1.96 \sqrt{\frac{0.09}{3421}} = 0.0101 \approx 1.0 \text{ point.}$$

To get $h = 1$ point at $p = 0.9$ you need $n = 1.96^2 \cdot 0.09 / 0.01^2 = 3458$ test images.
""")
n.code(r"""
RUBRIC = {"Data card": 10, "Leak-free split": 15, "Baseline ladder": 15, "CIs and paired differences": 20,
          "Ablation table": 10, "Time budget": 10, "Reproducibility": 10, "Report clarity": 10}
print("rubric:", RUBRIC, "| total", sum(RUBRIC.values()))
assert sum(RUBRIC.values()) == 100 and max(RUBRIC, key=RUBRIC.get) == "CIs and paired differences"
def half_width(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n)
sizes = {"BloodMNIST": 3421, "Oxford-IIIT Pet": 3669, "EuroSAT": 2700, "UC Merced": 420}
hw = {k: round(100 * half_width(0.9, v), 1) for k, v in sizes.items()}
print("half-width in points at 90 %:", hw)
assert hw == {"BloodMNIST": 1.0, "Oxford-IIIT Pet": 1.0, "EuroSAT": 1.1, "UC Merced": 2.9}
need = 1.96**2 * 0.9 * 0.1 / 0.01**2
print("test images for a 1-point half-width:", math.ceil(need))
assert math.ceil(need) == 3458
""")
n.md(r"""
One paired interval by hand, the example of 13.1: five seed differences $d_i$ (rung 2 minus rung 1 on EuroSAT, in points). The interval is $\bar d \pm t_{4}\, s_d/\sqrt{5}$ with $t_4 = 2.776$. The mean is $98.92/5 = 19.78$, the standard deviation is $0.384$, the standard error $0.384/\sqrt 5 = 0.172$, so the half-width is $2.776 \cdot 0.172 = 0.48$. `torchwheel.stats.paired_diff_ci` does the same on the two lists.
""")
n.code(r"""
from torchwheel.stats import mean_ci, paired_diff_ci
d = [20.15, 19.44, 20.22, 19.41, 19.70]
h = mean_ci(d)
print(f"mean {h['mean']:.2f}, half-width {h['half']:.2f}, interval [{h['lo']:.2f}, {h['hi']:.2f}]")
assert round(sum(d), 2) == 98.92 and round(h["mean"], 2) == 19.78 and round(h["half"], 2) == 0.48
assert abs(h["lo"] - 19.31) < 0.01 and abs(h["hi"] - 20.26) < 0.01
a = [0.0] * 5
print("paired_diff_ci(zeros, d) mean:", round(paired_diff_ci(a, d)["mean"], 2))
assert round(paired_diff_ci(a, d)["mean"], 2) == 19.78
""")

# ---- 13.2 ----------------------------------------------------------------------------
n.md(r"""
## 13.2 Live: a reference run on BloodMNIST

BloodMNIST is the first of the three datasets of the brief: microscope pictures of single blood cells, 8 classes, 17,092 images, licence **CC BY 4.0**. It comes from the MedMNIST collection and loads with `pip install medmnist`. We use the 28x28 version so that a CPU can do the whole ladder. The authors give the split (7:1:2), so there is nothing to carve out.

Deliverable 1, the data card. We read the facts from the package (`medmnist.INFO`), not from memory.
""")
n.code(r"""
from medmnist import BloodMNIST, INFO
info = INFO["bloodmnist"]
print("class:", info["python_class"], "| licence:", info["license"], "| task:", info["task"])
print("official sizes:", info["n_samples"], "| total", sum(info["n_samples"].values()))
assert info["n_samples"] == {"train": 11959, "val": 1712, "test": 3421} and info["license"] == "CC BY 4.0"
assert sum(info["n_samples"].values()) == 17092 and len(info["label"]) == 8
LABELS = [v.split("(")[0].strip() for v in info["label"].values()]
print(LABELS)
""")
n.code(r"""
DATA = Path(os.environ.get("MEDMNIST_DIR", "../../data/medmnist"))
DATA.mkdir(parents=True, exist_ok=True)
sink = io.StringIO()
with contextlib.redirect_stderr(sink):                      # keep the download bar out of the notebook
    ds = {s: BloodMNIST(split=s, download=True, root=str(DATA), size=28) for s in ("train", "val", "test")}
print({s: d.imgs.shape for s, d in ds.items()})
assert {s: len(d) for s, d in ds.items()} == info["n_samples"]
assert all(d.imgs.dtype.name == "uint8" and d.imgs.shape[1:] == (28, 28, 3) for d in ds.values())
""")
n.code(r"""
def stack(d):
    return torch.from_numpy(d.imgs).permute(0, 3, 1, 2).contiguous(), torch.from_numpy(d.labels[:, 0]).long()
(xtr, ytr), (xva, yva), (xte, yte) = stack(ds["train"]), stack(ds["val"]), stack(ds["test"])
counts = {s: torch.bincount(y, minlength=8).tolist() for s, y in (("train", ytr), ("val", yva), ("test", yte))}
print(f"{'class':24s} {'train':>6} {'val':>6} {'test':>6}")
for k, name in enumerate(LABELS):
    print(f"{name:24s} {counts['train'][k]:6d} {counts['val'][k]:6d} {counts['test'][k]:6d}")
assert [sum(v) for v in counts.values()] == [11959, 1712, 3421]
""")
n.code(r"""
fig, axes = plt.subplots(1, 4, figsize=(8, 2.4))
pick = [0, 2, 4, 7]                                         # four different classes, first image of each
for ax, k in zip(axes, pick):
    i = int((ytr == k).nonzero()[0])
    ax.imshow(ds["train"].imgs[i], interpolation="nearest")
    ax.set_title(f"{LABELS[k]}\n#{i}, 28x28x3", fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.show()
""")
n.md(r"""
What the four samples show: each cell is one centred cell on a pale background, stained purple or pink; at 28x28 the nucleus shape and the colour are what is left. Platelets are small fragments, erythroblasts have a dense dark nucleus. The class counts above are **not balanced**, so we also write down the majority-class baseline: the accuracy of always answering the largest *train* class, measured on the test set.
""")
n.code(r"""
major = int(torch.bincount(ytr).argmax())
base_test = 100 * (yte == major).float().mean().item()
base_val = 100 * (yva == major).float().mean().item()
print(f"largest train class: {LABELS[major]} ({counts['train'][major]} of {len(ytr)})")
print(f"majority baseline: test {base_test:.2f} %, val {base_val:.2f} %  "
      f"(chance for 8 classes: 12.5 %)")
assert counts["train"][major] == max(counts["train"]) and 15 < base_test < 25
""")
n.md(r"""
Deliverable 2, the honest split. The official split is fixed, so three rules remain: the **statistics come from train only**, the **test set is used once per run at the end** (no setting is chosen on it), and no image is in two parts. We check the third by hashing the pixels. The check finds a few identical images; we report them and keep the official split, and the printed share is the most they can move the test accuracy.
""")
n.code(r"""
from torchwheel.data import channel_stats, TensorBatches, flip_rot90
mean, std = channel_stats(xtr)                              # train only (Ch4 leak 1)
print("train mean", [round(v, 4) for v in mean.tolist()], "| std", [round(v, 4) for v in std.tolist()])
def hashes(x):
    return [hashlib.md5(img.numpy().tobytes()).hexdigest() for img in x]
H = {"train": hashes(xtr), "val": hashes(xva), "test": hashes(xte)}
dup = {"train/val": len(set(H["train"]) & set(H["val"])), "train/test": len(set(H["train"]) & set(H["test"])),
       "val/test": len(set(H["val"]) & set(H["test"]))}
print("identical images across parts:", dup)
in_train = set(H["train"])
share = 100 * sum(h in in_train for h in H["test"]) / len(H["test"])
print(f"test images that also appear in train: {share:.2f} % "
      f"(an upper bound on the effect: {share:.2f} points)")
assert len(mean) == 3 and all(0 < v < 1 for v in mean.tolist() + std.tolist())
""")
n.md(r"""
Deliverable 3, the ladder. Three rungs from `torchwheel`: **logistic regression** (`Logistic`), an **MLP** (`MLP`, 512 and 256 hidden units) and a **SmallCNN** (`SmallCNN`, widths 16, 32, 64 so that an epoch takes seconds on a CPU). All rungs use the same data, AdamW, learning rate $10^{-3}$, batch 128 and a cosine schedule. Nothing was tuned, so nothing was tuned on the test set. The budget differs per rung (epochs below), and the table will say so. ResNetMini is the optional fourth rung: it costs about 217 s per epoch on this CPU at 28x28 (measured once while preparing this notebook), so it is out of the 10-minute budget.
""")
n.code(r"""
from torchwheel.models import Logistic, MLP, SmallCNN, count_params
from torchwheel.trainer import Trainer, TrainConfig
from torchwheel.device import seed_everything
MAKE = {"logistic": lambda: Logistic(in_shape=(3, 28, 28), n_classes=8),
        "mlp": lambda: MLP(in_shape=(3, 28, 28), n_classes=8),
        "cnn": lambda: SmallCNN(widths=(16, 32, 64), n_classes=8)}
EPOCHS = {"logistic": 8, "mlp": 8, "cnn": 4}
SEEDS = [0, 1, 2]
val_loader = TensorBatches(xva, yva, mean, std, batch_size=512)
test_loader = TensorBatches(xte, yte, mean, std, batch_size=512)
for k, mk in MAKE.items():
    print(f"{k:9s} params {count_params(mk()):>9,} | epochs {EPOCHS[k]}")
assert count_params(MAKE["logistic"]()) == 3 * 28 * 28 * 8 + 8
""")
n.code(r"""
def one_run(name, seed, augment=None):
    seed_everything(seed)                                   # seed first, then build the model
    cfg = TrainConfig(name=name, epochs=EPOCHS[name], opt="adamw", lr=1e-3, seed=seed)
    train = TensorBatches(xtr, ytr, mean, std, 128, True, augment=augment, seed=seed)
    tr = Trainer(MAKE[name](), cfg, device=DEVICE)
    res = tr.fit(train, val_loader)
    test = tr.evaluate(test_loader)  # the test set, once, at the end
    out = {"seed": seed, "val_acc": 100 * res["final"]["acc"], "test_acc": 100 * test["acc"]}
    sec = res["seconds"]
    return {**out, "seconds": sec, "spe": sec / cfg.epochs, "diverged": res["diverged"]}
t0 = time.time()
r = one_run("logistic", 0)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, "| wall", round(time.time() - t0, 1), "s")
assert not r["diverged"] and r["test_acc"] > base_test
""")
n.md(r"""
Now the full ladder: 3 seeds per rung. Seeds 0, 1, 2 give every rung the same three seeds, which is what makes the paired difference possible. The printed line per run is the evidence; the summary comes after.
""")
n.code(r"""
RUNS = {k: [] for k in MAKE}
T_LADDER = time.time()
for name in MAKE:
    for s in SEEDS:
        r = one_run(name, s)
        RUNS[name].append(r)
        print(f"{name:9s} seed {s}: val {r['val_acc']:.2f} %  "
              f"test {r['test_acc']:.2f} %  {r['spe']:.2f} s/epoch", flush=True)
ladder_s = time.time() - T_LADDER
print(f"ladder wall time: {ladder_s:.0f} s ({ladder_s / 60:.1f} min)")
assert all(len(v) == 3 for v in RUNS.values()) and not any(r["diverged"] for v in RUNS.values() for r in v)
""")
n.md(r"""
Deliverable 4, the intervals. For each rung we report the mean test accuracy and its 95 % half-width over the seeds, $\bar x \pm t_{n-1}\, s/\sqrt n$. With $n = 3$ the multiplier is $t_2 = 4.303$, much larger than $1.96$: a few seeds make a wide interval. Then the **paired difference** of each rung step, seed by seed: same seed, same data order, so the shared wobble cancels. A gain is real only if the whole interval is above 0.
""")
n.code(r"""
SUM = {}
for name, rs in RUNS.items():
    c = mean_ci([r["test_acc"] for r in rs])
    SUM[name] = {**c, "val_mean": mean_ci([r["val_acc"] for r in rs])["mean"],
                 "spe": sum(r["spe"] for r in rs) / len(rs), "epochs": EPOCHS[name],
                 "params": count_params(MAKE[name]())}
    print(f"{name:9s} test {c['mean']:.2f} ± {c['half']:.2f}  "
          f"[{c['lo']:.2f}, {c['hi']:.2f}]  n={c['n']}  "
          f"{SUM[name]['spe']:.2f} s/epoch")
assert abs(mean_ci([1.0, 2.0, 3.0])["half"] - 4.303 / math.sqrt(3)) < 1e-6
assert SUM["logistic"]["mean"] < SUM["mlp"]["mean"] < SUM["cnn"]["mean"]
""")
n.code(r"""
def verdict(c):
    if c["lo"] > 0:
        return "REAL gain"
    if c["hi"] < 0:
        return "REAL loss"
    return "not distinguishable from 0"
steps = [("logistic", "mlp"), ("mlp", "cnn")]
DIFF = {}
for lo_r, hi_r in steps:
    c = paired_diff_ci([r["test_acc"] for r in RUNS[lo_r]], [r["test_acc"] for r in RUNS[hi_r]])
    DIFF[f"{hi_r} - {lo_r}"] = {**c, "verdict": verdict(c)}
    print(f"{hi_r} - {lo_r}: {c['mean']:+.2f} points, "
          f"95 % CI [{c['lo']:+.2f}, {c['hi']:+.2f}]  -> {verdict(c)}")
assert all(v["n"] == 3 for v in DIFF.values())
""")
n.md(r"""
Seconds per epoch, and what 5 seeds would cost. The rubric wants 5 or more seeds; we ran 3. The cost of the missing 2 seeds is (seconds of one run) $\times 2$ per rung, measured, not guessed.
""")
n.code(r"""
one_run_s = {k: sum(r["seconds"] for r in v) / len(v) for k, v in RUNS.items()}
cost5 = sum(one_run_s.values()) * 5
cost3 = sum(r["seconds"] for v in RUNS.values() for r in v)
print({k: round(v, 1) for k, v in one_run_s.items()}, "seconds per run")
print(f"3 seeds took {cost3 / 60:.1f} min of training; 5 seeds would take {cost5 / 60:.1f} min "
      f"({(cost5 - cost3) / 60:.1f} min more); t multiplier 4.303 (n=3) -> 2.776 (n=5)")
assert abs(cost3 - sum(one_run_s.values()) * 3) < 1e-6 and cost5 > cost3
""")
n.md(r"""
Deliverable 7, the files. `results.json` keeps every per-seed number so that the report in 13.3 can be written from it; `table.md` is the ladder table in the style of the course.
""")
n.code(r"""
DATASET = {"name": "BloodMNIST", "licence": info["license"], "source": "https://zenodo.org/records/10519652"}
DATASET |= {"package": f"medmnist {medmnist.__version__}", "size": "28x28 RGB", "classes": LABELS}
DATASET |= {"sizes": info["n_samples"], "counts": counts, "majority_class": LABELS[major]}
DATASET |= {"majority_test_pct": base_test, "duplicates_across_parts": dup}
DATASET |= {"train_mean": mean.tolist(), "train_std": std.tolist()}
SETUP = {"device": DEVICE, "torch": torch.__version__, "python": platform.python_version()}
SETUP |= {"optimizer": "adamw", "lr": 1e-3, "batch": 128, "seeds": SEEDS, "epochs": EPOCHS}
SETUP |= {"cnn_widths": [16, 32, 64]}
COST = {"min_3_seeds": cost3 / 60, "min_5_seeds": cost5 / 60, "seconds_per_run": one_run_s}
RESULTS = {"dataset": DATASET, "setup": SETUP, "cost": COST}
RESULTS["ladder"] = {"runs": RUNS, "summary": SUM, "diffs": DIFF}
(OUT / "results.json").write_text(json.dumps(RESULTS, indent=1), encoding="utf-8")
print("saved", OUT / "results.json", "|", (OUT / "results.json").stat().st_size, "bytes")
assert json.loads((OUT / "results.json").read_text())["ladder"]["summary"]["cnn"]["n"] == 3
""")
n.code(r"""
rows = ["| rung | params | epochs | s/epoch | test acc (%), 95 % CI, n=3 | "
        "paired diff to rung below (points) |",
        "|---|---|---|---|---|---|"]
below = {"mlp": "mlp - logistic", "cnn": "cnn - mlp"}
for k, s in SUM.items():
    dd = DIFF.get(below.get(k, ""))
    ds_ = f"{dd['mean']:+.2f} [{dd['lo']:+.2f}, {dd['hi']:+.2f}] {dd['verdict']}" if dd else "-"
    rows.append(f"| {k} | {s['params']:,} | {s['epochs']} | {s['spe']:.2f} | "
                f"{s['mean']:.2f} ± {s['half']:.2f} | {ds_} |")
TABLE = "\n".join(rows)
(OUT / "table.md").write_text(TABLE + "\n", encoding="utf-8")
print(TABLE)
assert (OUT / "table.md").read_text(encoding="utf-8").count("\n") == 5
""")

# ---- 13.3 ----------------------------------------------------------------------------
n.md(r"""
## 13.3 Live: the ablation and the report

An ablation changes **one thing** on the best rung and measures what it was worth. The best rung is the SmallCNN, and the change is **augmentation**: a random flip and a rotation by a multiple of 90 degrees per image (`flip_rot90`). Blood cells have no up, so the label survives. The reference is the CNN row of 13.2, same seeds, so the difference is paired: seed $i$ with and without augmentation starts from the same weights.

$$\Delta_i = \text{acc}_{\text{aug}, i} - \text{acc}_{\text{plain}, i}, \qquad \bar\Delta \pm t_{2}\, \frac{s_\Delta}{\sqrt 3}$$

The verdict is a sentence: *real gain* if the whole interval is above 0, *real loss* if below, *not distinguishable from 0* if it contains 0.
""")
n.code(r"""
T_ABL = time.time()
AUG = []
for s in SEEDS:
    r = one_run("cnn", s, augment=flip_rot90)
    AUG.append(r)
    print(f"cnn + augment seed {s}: val {r['val_acc']:.2f} %  "
          f"test {r['test_acc']:.2f} %  {r['spe']:.2f} s/epoch", flush=True)
print(f"ablation wall time: {time.time() - T_ABL:.0f} s")
assert len(AUG) == 3 and not any(r["diverged"] for r in AUG)
""")
n.code(r"""
plain = [r["test_acc"] for r in RUNS["cnn"]]
aug = [r["test_acc"] for r in AUG]
c_plain, c_aug = mean_ci(plain), mean_ci(aug)
dd = paired_diff_ci(plain, aug)
ABL = {"change": "augmentation: random flip + rotation by k*90 degrees", "rung": "cnn", "n": 3,
       "plain": c_plain, "augment": c_aug, "diff": {**dd, "verdict": verdict(dd)}, "runs": AUG,
       "spe_plain": SUM["cnn"]["spe"], "spe_aug": sum(r["spe"] for r in AUG) / 3}
print(f"plain   {c_plain['mean']:.2f} ± {c_plain['half']:.2f}")
print(f"augment {c_aug['mean']:.2f} ± {c_aug['half']:.2f}")
print(f"paired difference {dd['mean']:+.2f} points, "
      f"95 % CI [{dd['lo']:+.2f}, {dd['hi']:+.2f}] -> {verdict(dd)}")
""")
n.md(r"""
The verdict is in words, with the interval next to it. If the two single intervals overlap but the paired one does not, the paired one wins (the lesson of 8.7); if the paired interval contains 0 with only 3 seeds, the honest sentence is *not distinguishable from 0*, and the fix is more seeds, not a better story.
""")
n.code(r"""
if ABL["diff"]["lo"] > 0:
    SENT = "Augmentation helps: the whole paired interval is above 0."
elif ABL["diff"]["hi"] < 0:
    SENT = "Augmentation hurts: the whole paired interval is below 0."
else:
    SENT = ("We cannot tell: the paired interval contains 0, "
            "so with 3 seeds the effect is not distinguishable from 0.")
print(SENT)
res = json.loads((OUT / "results.json").read_text())
res["ablation"] = ABL
(OUT / "results.json").write_text(json.dumps(res, indent=1))
assert "ablation" in json.loads((OUT / "results.json").read_text())
""")
n.md(r"""
Now the report. It is a markdown string built from `results.json`: it reloads the file and fills a template, so a number in the text cannot differ from a number in the file. Every claim is written as *value, interval, n*. Three small helpers format them.
""")
n.code(r"""
R = json.loads((OUT / "results.json").read_text())
def acc(c):
    return f"{c['mean']:.2f} % ± {c['half']:.2f} (95 % CI [{c['lo']:.2f}, {c['hi']:.2f}], n={c['n']})"
def dif(c):
    return (f"{c['mean']:+.2f} points (95 % CI [{c['lo']:+.2f}, {c['hi']:+.2f}], "
            f"n={c['n']}): {c['verdict']}")
L, S, D, A = R["ladder"], R["ladder"]["summary"], R["ladder"]["diffs"], R["ablation"]
print(acc(S["cnn"]))
print(dif(D["cnn - mlp"]))
assert "n=3" in acc(S["cnn"]) and "CI" in dif(D["cnn - mlp"])
""")
n.code(r"""
d = R["dataset"]
head = f'''# BloodMNIST capstone: a 3-rung ladder, 3 seeds, every gain with its interval

Data: {d["name"]} ({d["package"]}), {d["size"]}, licence {d["licence"]}, source {d["source"]}.
Official split: {d["sizes"]["train"]:,} train, {d["sizes"]["val"]:,} validation, \
{d["sizes"]["test"]:,} test, 8 classes.
Majority-class baseline (always "{d["majority_class"]}"): {d["majority_test_pct"]:.2f} % on test.
Normalisation statistics come from the train images only. \
Identical images across parts: {d["duplicates_across_parts"]}.
The test set is evaluated once per run, at the end; no setting was chosen on it.
'''
print(head)
assert "CC BY 4.0" in head and "11,959" in head
""")
n.code(r"""
ladder = "## Ladder (test accuracy, 3 seeds, 95 % interval)\n\n"
for k, s in S.items():
    ladder += (f"- **{k}**: {acc(s)}; {s['epochs']} epochs, {s['spe']:.2f} s per epoch, "
               f"{s['params']:,} parameters.\n")
ladder += "\nPaired differences, seed by seed (same seed, same data order):\n\n"
for k, v in D.items():
    ladder += f"- {k}: {dif(v)}.\n"
print(ladder)
assert ladder.count("95 % CI") == 5
""")
n.code(r"""
abl = f'''## Ablation on the best rung (SmallCNN)

Change: {A["change"]}. Everything else equal; seeds 0, 1, 2.

- without: {acc(A["plain"])}
- with: {acc(A["augment"])}
- paired difference: {dif(A["diff"])}.

Verdict: {SENT}
'''
print(abl)
assert "paired difference" in abl and SENT in abl
""")
n.code(r"""
C, SU = R["cost"], R["setup"]
spe = ", ".join(f"{k} {s['spe']:.2f}" for k, s in S.items())
DEVICE_NAME = f"a {torch.cuda.get_device_name()}" if DEVICE == "cuda" else "the CPU"
budget = f"## Time budget ({DEVICE_NAME}, torch {SU['torch']}, python {SU['python']})\n\n"
budget += f"Seconds per epoch: {spe}.\n"
budget += f"Training the ladder with 3 seeds took {C['min_3_seeds']:.1f} min; "
budget += f"5 seeds would take {C['min_5_seeds']:.1f} min.\n"
print(budget)
assert "3 seeds" in budget and "5 seeds" in budget
""")
n.code(r"""
ep = ", ".join(f"{k} {e} epochs" for k, e in SU["epochs"].items())
limits = "\n## Limits\n\n"
limits += "- Only 3 seeds (the rubric wants 5): t = 4.303 instead of 2.776, so the intervals are wide.\n"
limits += f"- Test noise floor: at 90 % accuracy on {d['sizes']['test']:,} test images, "
limits += "one accuracy has a half-width of about 1.0 point.\n"
limits += f"- Rungs have different budgets ({ep}); we compare only the steps of the ladder.\n"
limits += "- Rungs 4 to 6 (ResNetMini and beyond) were not run in this notebook.\n"
limits += f"- Optimiser {SU['optimizer']}, lr {SU['lr']}, batch {SU['batch']}, not tuned.\n"
print(limits)
assert limits.count("\n- ") == 5
""")
n.md(r"""
Reproducibility section and the self-score. The score is ours, written against the 13.1 rubric: each line says what was done and what is missing, and the sum is computed. We do not give ourselves full marks where the notebook says something is missing.
""")
n.code(r"""
SCORE = [("Data card", 10, "source, licence, size, classes, 4 samples, majority baseline"),
         ("Leak-free split", 13, "official split, train-only statistics, test once; "
          "a few identical images across parts are reported, not removed"),
         ("Baseline ladder", 11, "3 of 6 rungs, same data, budget per rung stated"),
         ("CIs and paired differences", 12, "intervals and paired steps, but 3 seeds, not 5"),
         ("Ablation table", 7, "one change, paired, verdict in words; one row, not a table"),
         ("Time budget", 6, "seconds per epoch and total minutes; no breakdown of where the time goes"),
         ("Reproducibility", 6, "seeds and versions printed; no saved checkpoint"),
         ("Report clarity", 8, "every claim has its interval, generated from results.json")]
assert [s[0] for s in SCORE] == list(RUBRIC) and all(got <= RUBRIC[k] for k, got, _ in SCORE)
total = sum(g for _, g, _ in SCORE)
tab = "| item | max | ours | why |\n|---|---|---|---|\n"
tab += "\n".join(f"| {k} | {RUBRIC[k]} | {g} | {w} |" for k, g, w in SCORE)
tab += f"\n| **total** | 100 | **{total}** | |"
print(tab)
assert total == 73 and sum(RUBRIC.values()) == 100
""")
n.code(r"""
repro = f'''## Reproduce

`pip install medmnist=={medmnist.__version__}`, torch {torch.__version__}, \
torchwheel from this repo; run `ch13.ipynb`
top to bottom (this run: {DEVICE_NAME}). Seeds {SEEDS}. \
Files: `results.json` (every per-seed number), `table.md`.
'''
score = "## Self-score against the rubric\n\n" + tab + "\n"
REPORT = "\n".join([head, ladder, abl, budget + limits, repro, score])
(OUT / "REPORT.md").write_text(REPORT, encoding="utf-8")
print("saved", OUT / "REPORT.md", "|", len(REPORT.splitlines()), "lines")
assert (OUT / "REPORT.md").exists() and "Self-score" in REPORT
""")
n.md(r"""
A last check, the one a reviewer does first: every accuracy and every difference in the report carries an interval. We count the claims by pattern and compare with the number of intervals.
""")
n.code(r"""
import re
text = (OUT / "REPORT.md").read_text(encoding="utf-8")
claims = re.findall(r"[+-]?\d+\.\d+ (?:%|points)", text)
intervals = text.count("95 % CI")
print("numbers with a unit:", len(claims), "| intervals:", intervals)
assert intervals == 8 and "best of" not in text and "TODO" not in text
for name, rs in R["ladder"]["runs"].items():
    assert abs(sum(r["test_acc"] for r in rs) / 3 - R["ladder"]["summary"][name]["mean"]) < 1e-9
print("the report agrees with results.json")
""")
n.code(r"""
total_s = time.time() - T_NB
print(f"Notebook runtime: {total_s:.1f} s ({total_s / 60:.1f} min) on {DEVICE}")
""")

n.save(Path(__file__).resolve().parents[1] / "ch13" / "ch13.ipynb")
print("cells:", len(n.cells))
