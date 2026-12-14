"""Source of repo/ch00/ch00.ipynb — Chapter 0: train a land-cover classifier in five minutes. Build: py -3.12 repo/_src/ch00.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md("""
# Chapter 0: Train a land-cover classifier in five minutes

The whole course in one run. We take 2,000 satellite tiles, train a small convolutional network on a plain CPU in under a minute, and measure how well it does on tiles it has never seen.

The data is EuroSAT: 27,000 tiles of 64×64 pixels in RGB, 10 land-cover classes, MIT licence. Lesson 4.1 opens it properly. Here we only use it.

Every training run has the same five jobs, the **training wheel**:

1. **data**: tiles and labels, in batches
2. **model**: a function with weights
3. **loss**: one number for how wrong the model is
4. **gradient**: which way each weight should move
5. **step**: move every weight a little

and one more job around the wheel: **measure**, on tiles the model has not seen. Each later chapter opens one job. Today we only run the wheel and watch it turn.
""")
n.code("""
import sys, os, time
from pathlib import Path

ON_COLAB = "google.colab" in sys.modules
TW = Path("..") / "torchwheel_dev"                      # the course package, one folder up from the notebook
if not TW.exists():                                      # Colab starts in /content, not in the notebook folder
    TW = Path("/content/repo/torchwheel_dev")
sys.path.insert(0, str(TW.resolve()))

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchwheel.data import load_eurosat, CLASSES
from torchwheel.models import SmallCNN, count_params

torch.set_num_threads(4)
torch.manual_seed(0)
print("torch", torch.__version__)
""")
n.code("""
# EuroSAT (Zenodo record 7711810, MIT licence, 94.7 MB): EuroSAT_RGB.zip unzips to a folder EuroSAT_RGB with the 10 class folders.
# On your own machine: download it from https://zenodo.org/records/7711810 and set DATA_DIR (or the EUROSAT_DIR variable).
# On Colab the next lines download and unzip it for you.
NB_DIR = Path("/content/repo/ch00") if ON_COLAB else Path.cwd()
DATA_DIR = Path(os.environ.get("EUROSAT_DIR", NB_DIR / ".." / ".." / "data" / "eurosat" / "EuroSAT_RGB"))   # change this path on your machine
if not DATA_DIR.is_dir():
    if ON_COLAB:
        import urllib.request, zipfile
        zip_path = DATA_DIR.parent / "EuroSAT_RGB.zip"
        DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
        print("downloading EuroSAT_RGB.zip from Zenodo (94.7 MB) to", zip_path)
        urllib.request.urlretrieve("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip", zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_DIR.parent)
        print("unzipped into", DATA_DIR)
    else:
        print("EuroSAT not found at", DATA_DIR, "- download EuroSAT_RGB.zip (link above), unzip it, and point DATA_DIR at the folder with the 10 class folders.")
CACHE = DATA_DIR.parent / "eurosat_u8.pt"      # one-file cache of all pixels, built on the first run
X, Y = load_eurosat(DATA_DIR, cache=CACHE)
print("tiles:", len(X), "| classes:", CLASSES)
""")
n.code("""
# 200 tiles per class = 2,000 tiles; per class 160 go to training and 40 to validation
g = torch.Generator().manual_seed(0)
tr, va = [], []
for c in range(10):
    idx = torch.nonzero(Y == c).flatten()
    idx = idx[torch.randperm(len(idx), generator=g)][:200]
    tr += idx[:160].tolist()
    va += idx[160:].tolist()
xtr, ytr, xva, yva = X[tr], Y[tr], X[va], Y[va]
print("train", tuple(xtr.shape), "| val", tuple(xva.shape))
print("per class, train:", torch.bincount(ytr).tolist(), "| val:", torch.bincount(yva).tolist())
""")
n.code("""
fig, axs = plt.subplots(2, 5, figsize=(10, 4.4))
for c, ax in enumerate(axs.flat):
    ax.imshow(xtr[ytr == c][0].permute(1, 2, 0).numpy(), interpolation="nearest")
    ax.set_title(CLASSES[c], fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()
""")
n.code("""
model = SmallCNN(widths=(16, 32, 64))
print("parameters:", count_params(model))
""")
n.code("""
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
epochs, bs = 12, 64
hist = {"loss": [], "acc": []}

def prep(x):                                            # uint8 0..255 to float 0..1, and 64x64 to 32x32: keeps a CPU run short
    return F.avg_pool2d(x.float() / 255, 2)

t0 = time.time()
for epoch in range(1, epochs + 1):
    t1 = time.time()
    model.train()
    order = torch.randperm(len(xtr), generator=g)
    total = 0.0
    for i in range(0, len(xtr), bs):
        b = order[i:i + bs]
        xb, yb = prep(xtr[b]), ytr[b]                   # data: a batch of tiles, scaled to 0..1
        logits = model(xb)                              # model: tiles in, ten scores out
        loss = F.cross_entropy(logits, yb)              # loss: one number for how wrong we are
        opt.zero_grad()
        loss.backward()                                 # gradient: which way each weight should move
        opt.step()                                      # step: move every weight a little
        total += loss.item() * len(b)
    model.eval()                                        # measure: tiles the model has never trained on
    with torch.no_grad():
        acc = (model(prep(xva)).argmax(1) == yva).float().mean().item()
    hist["loss"].append(total / len(xtr)); hist["acc"].append(acc)
    print(f"epoch {epoch}  train loss {hist['loss'][-1]:.2f}  val acc {100 * acc:.1f} %  {time.time() - t1:.1f} s")
seconds = time.time() - t0
print(f"done: {epochs * ((len(xtr) + bs - 1) // bs)} steps in {seconds:.0f} s")
""")
n.code("""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
a1.plot(range(1, epochs + 1), hist["loss"], marker="o")
a1.set_title("train loss"); a1.set_xlabel("epoch")
a2.plot(range(1, epochs + 1), [100 * a for a in hist["acc"]], marker="o")
a2.axhline(10, color="grey", linestyle="--")
a2.text(1, 12, "chance: 10 %", color="grey")
a2.set_title("validation accuracy (%)"); a2.set_xlabel("epoch"); a2.set_ylim(0, 100)
plt.tight_layout()
plt.show()
""")
n.code("""
with torch.no_grad():
    pred = model(prep(xva)).argmax(1)
pick = torch.arange(0, 400, 50)                          # eight validation tiles, one in every fifty
fig, axs = plt.subplots(2, 4, figsize=(10, 5))
for k, ax in zip(pick.tolist(), axs.flat):
    ax.imshow(xva[k].permute(1, 2, 0).numpy(), interpolation="nearest")
    ax.set_title(f"true {CLASSES[yva[k]]}\\npred {CLASSES[pred[k]]}", fontsize=8, color="green" if pred[k] == yva[k] else "red")
    ax.axis("off")
plt.tight_layout()
plt.show()
""")
n.code("""
results = []                                             # the ablation table starts here
results.append({"run": "baseline", "model": "SmallCNN 16-32-64", "train_n": len(xtr),
                "val_acc": round(100 * hist["acc"][-1], 1), "seconds": round(seconds)})
for r in results:
    print(r)
""")
n.md("""
## One run is not a result

We have a number, and a good one. But it comes from one seed, one split, one run. Change the seed and it moves a little. That is why every later chapter reports many runs and changes one thing at a time.

Next: lesson 0.2. One line of code breaks this whole run, silently. No error, no warning, and the accuracy still looks fine.
""")

out = Path(__file__).resolve().parent.parent / "ch00" / "ch00.ipynb"
n.save(out)
print("wrote", out, len(n.cells), "cells")
