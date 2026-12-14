"""Source of repo/ch04/ch04.ipynb — Chapter 4: EuroSAT data, loaders, splits, leaks, pipelines, rung 1. Build: py -3.12 repo/_src/ch04.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md("""
# Chapter 4: Data — EuroSAT, loaders, splits and leaks

We meet the dataset the whole course uses, look at real tiles, wrap them in a `Dataset` and a `DataLoader`, split them honestly, see three leaks in small, build the input pipeline, and train rung 1 of the accuracy ladder: logistic regression.

Everything here runs on a plain CPU. The one slow step is reading 27,000 JPEG files once (about a minute); after that the tiles are cached in a single file.
""")
n.code("""
import sys, os, io, hashlib, math
from pathlib import Path

ON_COLAB = "google.colab" in sys.modules
TW = Path("..") / "torchwheel_dev"                      # the course package, one folder up from the notebook
if not TW.exists():                                      # Colab starts in /content, not in the notebook folder
    TW = Path("/content/repo/torchwheel_dev")
sys.path.insert(0, str(TW.resolve()))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, RandomSampler
from torchwheel.data import load_eurosat, stratified_split      # course package: cached loader and the course split

torch.set_num_threads(4)
print("torch", torch.__version__)

# EuroSAT (Zenodo record 7711810, MIT licence, 94.7 MB): EuroSAT_RGB.zip unzips to a folder EuroSAT_RGB with the 10 class folders.
# On your own machine: download it from https://zenodo.org/records/7711810 and set DATA_DIR (or the EUROSAT_DIR variable).
# On Colab the next lines download and unzip it for you.
NB_DIR = Path("/content/repo/ch04") if ON_COLAB else Path.cwd()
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
CACHE = DATA_DIR.parent / "eurosat_u8.pt"      # one-file cache of all pixels, built below
print("data found:", DATA_DIR.is_dir())
""")

# ---- 4.1 ----------------------------------------------------------------------------
n.md("## 4.1 Meet EuroSAT: source, classes, 4 real tiles")
n.code("""
classes = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
counts = {c: len([f for f in os.listdir(DATA_DIR / c) if f.endswith(".jpg")]) for c in classes}
total = sum(counts.values())
for i, c in enumerate(classes):
    print(f"{i}  {c:22s} {counts[c]:5d}  {100 * counts[c] / total:4.1f} %")
print("total", total, "| classes", len(classes))
print("smallest:", min(counts, key=counts.get), min(counts.values()), "| largest:", max(counts.values()))
""")
n.code("""
def load_pil(tile):                      # tile like "Highway_1"
    return Image.open(DATA_DIR / tile.split("_")[0] / f"{tile}.jpg").convert("RGB")

hook = ["Highway_1", "River_1", "Industrial_4", "Residential_1"]
fig, axs = plt.subplots(1, 4, figsize=(10, 2.8))
for ax, t in zip(axs, hook):
    ax.imshow(load_pil(t), interpolation="nearest")
    ax.set_title(t, fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()
""")
n.code("""
# One tile opened: it is just numbers.
x = torch.from_numpy(np.array(load_pil("Highway_1"))).permute(2, 0, 1).contiguous()
print("shape", tuple(x.shape), "| dtype", x.dtype, "| numbers per tile", x.numel())
print("min/max", int(x.min()), int(x.max()))
print("channel means R,G,B:", [round(float(x[k].float().mean()), 1) for k in range(3)])
print("top-left 4x4 of the red channel:")
print(x[0, :4, :4])
print("JPEG file size on disk:", (DATA_DIR / "Highway" / "Highway_1.jpg").stat().st_size, "bytes")
""")
n.code("""
# Two hard pairs: crops look alike, pasture and herbaceous vegetation look alike.
pairs = [("AnnualCrop_3", "PermanentCrop_8"), ("Pasture_3", "HerbaceousVegetation_24")]
fig, axs = plt.subplots(1, 4, figsize=(10, 2.8))
for ax, t in zip(axs, [t for p in pairs for t in p]):
    ax.imshow(load_pil(t), interpolation="nearest")
    ax.set_title(t, fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()
for a, b in pairs:
    ma = [round(float(np.array(load_pil(a))[..., k].mean()), 1) for k in range(3)]   # channel means, one decimal
    mb = [round(float(np.array(load_pil(b))[..., k].mean()), 1) for k in range(3)]
    print(a, "vs", b, "| mean gap per channel:", [round(abs(u - v), 1) for u, v in zip(ma, mb)])
""")
n.code("""
# Memory arithmetic for the whole dataset (64 x 64 x 3 = 12,288 numbers per tile)
per_tile = 3 * 64 * 64
print("uint8  :", round(total * per_tile / 1e6, 1), "MB")
print("float32:", round(total * per_tile * 4 / 1e6, 1), "MB  (4x bigger)")
print("a 224x224 version of the same data in float32:", round(total * 3 * 224 * 224 * 4 / 1e9, 1), "GB")
""")

# ---- 4.2 ----------------------------------------------------------------------------
n.md("## 4.2 Dataset and DataLoader: what a batch really is")
n.code("""
class EuroSAT(Dataset):
    # Two methods are the whole contract: __len__ and __getitem__.
    def __init__(self, root):
        root = Path(root)
        self.classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        self.items = []                       # (path, label), listed once; pixels are read only on demand
        for k, c in enumerate(self.classes):
            for f in sorted(os.listdir(root / c)):
                if f.endswith(".jpg"):
                    self.items.append((str(root / c / f), k))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        arr = np.array(Image.open(path).convert("RGB"))                # (64, 64, 3) uint8
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous(), label   # (3, 64, 64) uint8

ds = EuroSAT(DATA_DIR)
print("len:", len(ds))
print("first files:", [Path(p).name for p, _ in ds.items[:4]])
print("last file  :", Path(ds.items[-1][0]).name)
""")
n.code("""
x, y = ds[3002]
print(Path(ds.items[3002][0]).name, "| label", y, "=", ds.classes[y])
print("tile", tuple(x.shape), x.dtype, "| pixel (0,0) RGB =", x[:, 0, 0].tolist())
xf = x.float() / 255
print("as float in [0,1]: min", round(float(xf.min()), 4), "max", round(float(xf.max()), 4), "mean", round(float(xf.mean()), 3))
""")
n.code("""
# Without shuffling, the first batch is one class only (the files are sorted by class).
dl_seq = DataLoader(ds, batch_size=64)
xb, yb = next(iter(dl_seq))
print("sequential first batch classes:", sorted(set(yb.tolist())))

# With a seeded shuffle the batch mixes the classes. We build the sampler ourselves to see the indices.
sampler = RandomSampler(ds, generator=torch.Generator().manual_seed(0))
dl = DataLoader(ds, batch_size=64, sampler=sampler)
xb, yb = next(iter(dl))
order = list(RandomSampler(ds, generator=torch.Generator().manual_seed(0)))
print("first 8 indices of epoch 1:", order[:8])
print("their labels              :", yb[:8].tolist())
print("classes in the shuffled first batch:", len(set(yb.tolist())), "of 10")
""")
n.code("""
print("one batch:  x", tuple(xb.shape), xb.dtype, "| y", tuple(yb.shape), yb.dtype)
print("bytes in one float32 batch of 64:", 64 * 12288 * 4)
print("steps per epoch:", len(DataLoader(ds, batch_size=64)), "| with drop_last:", len(DataLoader(ds, batch_size=64, drop_last=True)))
last = DataLoader(ds, batch_size=64, sampler=range(26944, 27000))     # the remainder: 27000 - 421*64 = 56 tiles
print("last (short) batch:", tuple(next(iter(last))[0].shape))
""")
n.code("""
# Read every tile once into one uint8 tensor (same order as the Dataset: class, then file name as a string) and cache it.
X_u8, Y = load_eurosat(DATA_DIR, cache=CACHE)
print(X_u8.shape, X_u8.dtype, Y.shape, Y.dtype)
print("same tile as ds[3002]:", torch.equal(X_u8[3002], ds[3002][0]))
""")

# ---- 4.3 ----------------------------------------------------------------------------
n.md("## 4.3 Splits: train/val/test and stratification")
n.code("""
FR = (0.8, 0.1, 0.1)
exp_test = [c // 10 for c in (counts[k] for k in classes)]       # 300 / 250 / 200 per class

def random_split(seed):
    g = torch.Generator().manual_seed(seed)
    p = torch.randperm(len(Y), generator=g)
    a, b = round(len(Y) * FR[0]), round(len(Y) * FR[1])
    return p[:a], p[a:a + b], p[a + b:]

def per_class(idx):
    return [int((Y[idx] == k).sum()) for k in range(10)]

# Plain random split, searched over 100 seeds for the one that drifts most from the expected counts.
drifts = []
for seed in range(100):
    te = random_split(seed)[2]
    drifts.append(max(abs(a - b) for a, b in zip(per_class(te), exp_test)))
worst_seed = max(range(100), key=lambda s: drifts[s])
print("median drift over 100 seeds:", sorted(drifts)[50], "tiles | worst seed:", worst_seed, "drift", drifts[worst_seed])
te = random_split(worst_seed)[2]
print("expected test counts:", exp_test)
print("random test counts  :", per_class(te))
""")
n.code("""
# The course split lives in the package: each class is shuffled alone (torch.randperm, seed 0) and cut 80/10/10.
sp = stratified_split(Y, seed=0)
tr, va, te = (torch.tensor(sp[k]) for k in ("train", "val", "test"))
print("sizes train/val/test:", len(tr), len(va), len(te))
print(f"{'class':22s} train  val test")
for k, c in enumerate(classes):
    print(f"{c:22s} {per_class(tr)[k]:5d} {per_class(va)[k]:4d} {per_class(te)[k]:4d}")
""")
n.code("""
# Checks: no tile in two parts, every tile used, the same seed gives the same split.
s = [set(p.tolist()) for p in (tr, va, te)]
print("overlaps:", len(s[0] & s[1]), len(s[0] & s[2]), len(s[1] & s[2]), "| union size:", len(s[0] | s[1] | s[2]))
sp2 = stratified_split(Y, seed=0)
tr2, te2 = torch.tensor(sp2["train"]), torch.tensor(sp2["test"])
print("same seed -> same split:", torch.equal(tr, tr2) and torch.equal(te, te2))
print("a different seed moves", len(set(te.tolist()) - set(stratified_split(Y, seed=1)["test"])), "of the 2700 test tiles")
# The error bar of a 2700-tile test set at 90 % accuracy (points):
print("standard error at 90 % on 200 tiles:", round(100 * math.sqrt(0.9 * 0.1 / 200), 1), "| on 300 tiles:", round(100 * math.sqrt(0.9 * 0.1 / 300), 1))
""")

# ---- 4.4 ----------------------------------------------------------------------------
n.md("""
## 4.4 Three leaks: normalisation, duplicates, tuning on test

One rule: nothing about the test set may influence training. Not the weights, not the inputs, not our choices. Here are the three quiet ways it happens, each shown small.
""")
n.md("**Leak 1: normalisation statistics computed on all tiles.**")
n.code("""
def chan_stats(idx):
    xs = X_u8[idx].float().div(255)
    return xs.mean((0, 2, 3)), xs.std((0, 2, 3))

m_all, s_all = chan_stats(torch.arange(len(Y)))
m_tr, s_tr = chan_stats(tr)
m_te, s_te = chan_stats(te)
f = lambda t: [round(float(v), 4) for v in t]
print("mean all  :", f(m_all)); print("mean train:", f(m_tr)); print("mean test :", f(m_te))
print("std  all  :", f(s_all)); print("std  train:", f(s_tr)); print("std  test :", f(s_te))
print("largest mean shift, in units of std:", round(float(((m_all - m_tr).abs() / s_tr).max()), 4))
""")
n.code("""
# The effect on one tile is tiny here, because the test tiles are 10 % of a well-mixed set.
t0 = X_u8[te[0]].float().div(255)
z_leak = ((t0 - m_all.view(3, 1, 1)) / s_all.view(3, 1, 1)).mean((1, 2))
z_ok = ((t0 - m_tr.view(3, 1, 1)) / s_tr.view(3, 1, 1)).mean((1, 2))
print("tile mean after normalising, leaky:", f(z_leak))
print("tile mean after normalising, clean:", f(z_ok))
print("Rule: compute mean/std on the TRAIN tiles only, then apply them to val and test.")
""")
n.md("**Leak 2: a near-duplicate on both sides of the split.** An exact-copy check (md5) finds nothing in EuroSAT, but a re-saved copy of a tile has different bytes and the same picture.")
n.code("""
# 1. exact copies: hash every file's bytes.
md5s = [hashlib.md5(Path(p).read_bytes()).hexdigest() for p, _ in ds.items]
print("files:", len(md5s), "| unique md5:", len(set(md5s)))
""")
n.code("""
# 2. plant 200 re-saved copies (JPEG quality 85) and see what each detector says.
def resave(i, q=85):
    im = Image.fromarray(X_u8[i].permute(1, 2, 0).numpy())
    bio = io.BytesIO(); im.save(bio, "JPEG", quality=q)
    return bio.getvalue(), Image.open(io.BytesIO(bio.getvalue())).convert("RGB")

def ahash(im):
    # average hash: 8x8 grayscale, each cell 1 if brighter than the mean -> 64 bits
    g = np.array(im.convert("L").resize((8, 8), Image.BOX)).astype(np.float64).ravel()
    return int(np.sum((g > g.mean()).astype(np.uint64) << np.arange(64, dtype=np.uint64)))

ham = lambda a, b: bin(a ^ b).count("1")
# 200 textured tiles (grayscale std >= 20), chosen with a seeded numpy generator, as in Lesson 4.4.
r, g_, b_ = (X_u8[:, k].to(torch.int64) for k in range(3))
gray = ((r * 19595 + g_ * 38470 + b_ * 7471 + 32768) >> 16).double()      # PIL's "L" conversion
gstd = gray.flatten(1).std(1, unbiased=False).numpy()
rs = np.random.RandomState(4)
pool = np.nonzero(gstd >= 20)[0]
orig = np.sort(rs.choice(pool, 200, replace=False)).tolist()
print("textured tiles:", len(pool), "| planted:", len(orig))
md_differs, near = 0, 0
dists = []
for i in orig:
    raw, copy_im = resave(i)
    h0 = ahash(Image.fromarray(X_u8[i].permute(1, 2, 0).numpy()))
    d = ham(h0, ahash(copy_im))
    dists.append(d)
    md_differs += hashlib.md5(raw).hexdigest() != md5s[i]
    near += d <= 2
print("copies with different md5:", md_differs, "of 200 (exact-copy check misses them)")
print("copies found by average hash (distance <= 2):", near, "of 200 | <= 6:", int((np.array(dists) <= 6).sum()), "| mean distance", round(float(np.mean(dists)), 2))
print("(flat tiles such as SeaLake are the hash's weak spot: with almost no texture, tiny changes flip bits)")
hashes = {}
def hash_of(i):
    if i not in hashes:
        hashes[i] = ahash(Image.fromarray(X_u8[i].permute(1, 2, 0).numpy()))
    return hashes[i]
pairs_ = rs.choice(pool, (2000, 2))
pairs_ = pairs_[pairs_[:, 0] != pairs_[:, 1]]
rnd = [ham(hash_of(int(a)), hash_of(int(b))) for a, b in pairs_]
print("random textured pairs: mean distance", round(float(np.mean(rnd)), 1), "| share <= 2:", np.mean(np.array(rnd) <= 2))
""")
n.code("""
# 3. in a plain shuffled split, how many twin pairs end up split across parts?
tot = len(Y) + 200
perm = torch.randperm(tot, generator=torch.Generator().manual_seed(7))
a, b = round(tot * 0.8), round(tot * 0.1)
part = torch.empty(tot, dtype=torch.long)
part[perm[:a]], part[perm[a:a + b]], part[perm[a + b:]] = 0, 1, 2
po, pc = part[torch.tensor(orig)], part[len(Y) + torch.arange(200)]
straddle = lambda u, v: int((((po == u) & (pc == v)) | ((po == v) & (pc == u))).sum())
print("pairs with one copy in train and one in test:", straddle(0, 2), "(expected about", round(200 * 2 * 0.8 * 0.1), ")")
print("pairs split across any two parts            :", straddle(0, 1) + straddle(0, 2) + straddle(1, 2))
print("Fix: group the twins first, then split by group so both copies land in one part.")
""")
n.md("**Leak 3: tuning on the test set.** Made-up numbers: 20 configurations that are all truly 80 % accurate. Whoever picks the best one by its test score reports a number that is too good.")
n.code("""
TRUE, K, ntest = 0.80, 20, 2700
gs = torch.Generator().manual_seed(3)
scores = torch.binomial(torch.full((K,), float(ntest)), torch.full((K,), TRUE), generator=gs) / ntest
print("20 test scores (%):", [round(100 * float(s), 1) for s in scores])
print("best of 20:", round(100 * float(scores.max()), 1), "| every config is truly", 100 * TRUE)
fresh = float(torch.binomial(torch.tensor(float(ntest)), torch.tensor(TRUE), generator=gs)) / ntest
print("the chosen model on fresh tiles:", round(100 * fresh, 1))
""")
n.code("""
# The size of the effect, averaged over 2000 repeats.
def sim(K_, n_, seed, rep=2000):
    g = torch.Generator().manual_seed(seed)
    sc = torch.binomial(torch.full((rep, K_), float(n_)), torch.full((rep, K_), TRUE), generator=g) / n_
    return 100 * float(sc.max(1).values.mean())

for K_ in (1, 5, 20, 100):
    print(f"best of {K_:3d} configs, 2700 test tiles: inflation {sim(K_, 2700, 103) - 80:+.1f} points")
print("best of 20 on only 270 test tiles:", f"{sim(20, 270, 102) - 80:+.1f} points")
print("Fix: choose on the validation set; touch the test set once, at the very end.")
""")

# ---- 4.5 ----------------------------------------------------------------------------
n.md("""
## 4.5 Pipelines live: transforms v2

The 2026 way: tensors stay `uint8` until the last moment, then `ToDtype(scale=True)` and `Normalize`. The old `ToTensor` is gone; we do not use it.
""")
n.code("""
from torchvision.transforms.v2 import Compose, RandomHorizontalFlip, RandomVerticalFlip, ToDtype, Normalize

mean, std = m_tr, s_tr                       # TRAIN statistics only (leak 1)
eval_tf = Compose([ToDtype(torch.float32, scale=True), Normalize(mean.tolist(), std.tolist())])
train_tf = Compose([RandomHorizontalFlip(), RandomVerticalFlip(), eval_tf])    # satellite tiles have no "up"

tile = X_u8[3002]
a = eval_tf(tile)
print("eval  :", tuple(a.shape), a.dtype, "| mean per channel", [round(float(v), 3) for v in a.mean((1, 2))])
torch.manual_seed(0)
outs = [train_tf(tile) for _ in range(4)]
print("train : 4 draws of the same tile differ from the plain tile?", [not torch.equal(o, a) for o in outs], "(random flips; some draws leave the tile unflipped)")
""")
n.code("""
class EuroTiles(Dataset):
    # the in-memory version of the Dataset above: the transform is applied per item
    def __init__(self, x_u8, y, idx, tf):
        self.x, self.y, self.idx, self.tf = x_u8, y, idx, tf
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, j):
        i = int(self.idx[j])
        return self.tf(self.x[i]), int(self.y[i])

train_ds = EuroTiles(X_u8, Y, tr, train_tf)
val_ds = EuroTiles(X_u8, Y, va, eval_tf)
g = torch.Generator().manual_seed(0)
dl = DataLoader(train_ds, batch_size=64, shuffle=True, generator=g, num_workers=0)   # workers: see the note below
xb, yb = next(iter(dl))
print("train batch:", tuple(xb.shape), xb.dtype, "| labels", yb.dtype, "| batches per epoch:", len(dl))
print("batch mean/std per channel:", [round(float(v), 2) for v in xb.mean((0, 2, 3))], [round(float(v), 2) for v in xb.std((0, 2, 3))])
""")
n.md("""
`num_workers=0` keeps the notebook portable (on Windows and macOS worker processes need a `__main__` guard). With JPEG files on disk, workers pay off because decoding is slow. Our tiles are already in memory, so they would not help here.
""")
n.code("""
# The course package keeps the tensors in memory and slices batches: same contract, no per-item Python.
from torchwheel.data import TensorBatches, flip_rot90

tb = TensorBatches(X_u8[va], Y[va], mean, std, batch_size=64, shuffle=False)
xv_pkg, _ = next(iter(tb))
xv_tf, _ = next(iter(DataLoader(val_ds, batch_size=64)))
print("package loader == transforms v2 on the same tiles:", torch.allclose(xv_pkg, xv_tf, atol=1e-6))

# Augmentation must be PER SAMPLE. One random choice for the whole batch is a different (weaker) thing.
g = torch.Generator().manual_seed(0)
xs = torch.arange(8.0).view(8, 1, 1, 1).expand(8, 1, 2, 2).clone()
xs[:, :, :, 1] += 0.5                       # make left and right columns differ so a flip is visible
flipped = flip_rot90(xs, g)
print("tiles changed by the per-sample augmentation:", int((flipped != xs).flatten(1).any(1).sum()), "of 8")
""")

# ---- 4.6 ----------------------------------------------------------------------------
n.md("""
## 4.6 Leaky vs clean, measured

Short CPU version. A memoriser (1-nearest-neighbour on 8x8 colour thumbnails, 192 numbers per tile) shows what a leak is worth. The full experiment, with confidence intervals over seeds and the other leaks measured on trained networks, is in the experiment lesson.
""")
n.code("""
def thumb_of(im):
    # 8x8 colour thumbnail (box filter), 192 numbers in [0, 1]
    return np.array(im.convert("RGB").resize((8, 8), Image.BOX)).ravel().astype(np.float32) / 255.0

TH = torch.from_numpy(np.stack([thumb_of(Image.fromarray(X_u8[i].permute(1, 2, 0).numpy())) for i in range(len(Y))]))
print("thumbnail matrix:", tuple(TH.shape))

def nn1(xtr, ytr, xte):
    return ytr[torch.cdist(xte, xtr).argmin(1)]

clean = float((nn1(TH[tr], Y[tr], TH[te]) == Y[te]).float().mean())
print("clean: 1-NN test accuracy:", round(100 * clean, 1), "% (chance is 10 %)")
""")
n.code("""
# Leak: 270 test tiles (10 %) also have a re-saved copy sitting in the training set.
sel = te[torch.randperm(len(te), generator=torch.Generator().manual_seed(11))[:270]]
copies = []
for i in sel.tolist():
    _, cim = resave(i)
    copies.append(torch.from_numpy(thumb_of(cim)))
Xc = torch.stack(copies)
leaky = float((nn1(torch.cat([TH[tr], Xc]), torch.cat([Y[tr], Y[sel]]), TH[te]) == Y[te]).float().mean())
print("leaky: 1-NN test accuracy:", round(100 * leaky, 1), "%")
print("inflation:", round(100 * (leaky - clean), 1), "points, from copies of only 10 % of the test tiles")
""")
n.code("""
# The normalisation leak, same recipe: stats from all tiles vs from train only, on the thumbnails.
mu_all, sd_all = TH.mean(0), TH.std(0)
mu_tr, sd_tr = TH[tr].mean(0), TH[tr].std(0)
a_leak = float((nn1((TH[tr] - mu_all) / sd_all, Y[tr], (TH[te] - mu_all) / sd_all) == Y[te]).float().mean())
a_ok = float((nn1((TH[tr] - mu_tr) / sd_tr, Y[tr], (TH[te] - mu_tr) / sd_tr) == Y[te]).float().mean())
print("normalised with ALL tiles :", round(100 * a_leak, 2), "%")
print("normalised with TRAIN only:", round(100 * a_ok, 2), "%")
print("difference:", round(100 * (a_leak - a_ok), 2), "points: tiny here, but the rule costs nothing to follow")
""")

# ---- 4.7 ----------------------------------------------------------------------------
n.md("""
## 4.7 Rung 1: logistic-regression baseline

The first rung of the accuracy ladder: one `Linear(12288, 10)` layer, no hidden layers. Full 64x64 tiles, the whole 21,600-tile training split (no subset, no downsampling): a single linear layer is cheap enough for a CPU. It trains in a minute or two.

Honest reading: this is **one seed**. The version with three seeds and a confidence interval comes in Chapter 5 (rung 2) and in the experiment lessons.
""")
n.code("""
from torchwheel import Trainer, TrainConfig
from torchwheel.models import Logistic, count_params
from torchwheel.data import TensorBatches

train_ld = TensorBatches(X_u8[tr], Y[tr], mean, std, batch_size=128, shuffle=True, seed=0)
val_ld = TensorBatches(X_u8[va], Y[va], mean, std, batch_size=512)
test_ld = TensorBatches(X_u8[te], Y[te], mean, std, batch_size=512)
print("parameters:", count_params(Logistic()), "= 12288 * 10 + 10")
print("majority-class baseline:", round(100 * counts[max(counts, key=counts.get)] / total, 1), "%  | chance: 10 %")
""")
n.code("""
from torchwheel import seed_everything
cfg = TrainConfig(name="rung1_logistic", epochs=15, opt="adamw", lr=1e-3, seed=0)
seed_everything(cfg.seed)                         # seed first, then build the model
model = Logistic()
trainer = Trainer(model, cfg, device="cpu")
res = trainer.fit(train_ld, val_ld)
for h in res["history"][::3] + [res["history"][-1]]:
    print(f"epoch {h['epoch']:2d}  train loss {h['train_loss']:.3f}  val loss {h['val_loss']:.3f}  val acc {100 * h['val_acc']:.1f} %")
""")
n.code("""
# The test set is touched once, at the end.
test = trainer.evaluate(test_ld)
print("rung 1 test accuracy:", round(100 * test["acc"], 1), "%  | test loss", round(test["loss"], 3))
print("(one seed, no error bar; your numbers will differ a little between machines)")
""")
n.code("""
# Which classes does a linear model find easy? Per-class recall on the test set.
model.eval()
with torch.no_grad():
    pred = torch.cat([model(x).argmax(1) for x, _ in test_ld])
for k, c in enumerate(classes):
    m = Y[te] == k
    print(f"{c:22s} recall {100 * float((pred[m] == k).float().mean()):5.1f} %")
""")

out = Path(__file__).resolve().parent.parent / "ch04" / "ch04.ipynb"
n.save(out)
print("wrote", out, len(n.cells), "cells")
