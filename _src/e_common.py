"""Shared cells of the four E notebooks (e1_7, e4_6, e4_7, e5_7): Colab-ready setup, data, split, dot-trainer.
Each cell is plain code that ends up visible in the notebook; nothing is imported from here at run time."""

SETUP = '''
import sys, os, io, time, math, json, statistics
from pathlib import Path

ON_COLAB = "google.colab" in sys.modules
TW = Path("..") / "torchwheel_dev"                      # the course package, one folder up from the notebook
if not TW.exists():                                      # Colab starts in /content, not in the notebook folder
    TW = Path("/content/repo/torchwheel_dev")
if not TW.exists():
    TW = Path("/content/tw")                             # the unpacked package from colab/build_cell.py
assert TW.exists(), "course files not found: upload the course repo folder (it holds torchwheel_dev and experiments) to /content/repo"
sys.path.insert(0, str(TW.resolve()))

import numpy as np
import torch
from PIL import Image
from torchwheel import Trainer, TrainConfig, seed_everything, mean_ci
from torchwheel.stats import paired_diff_ci
from torchwheel.device import pick_device
from torchwheel.data import CLASSES, TensorBatches, channel_stats, find_image_root, load_eurosat, stratified_split
from torchwheel.models import MLP, Logistic, count_params

DEVICE = pick_device()                                   # torch.accelerator when there is one (CUDA on Colab), else the CPU
SMOKE = DEVICE.type != "cuda"                            # no CUDA GPU: tiny sizes, only to check that the code runs
print("torch", torch.__version__, "| device", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "no CUDA GPU")
print("MODE:", "SMOKE (tiny sizes; these numbers are NOT results)" if SMOKE else "FULL (the real experiment)")
'''

DATA = '''
# EuroSAT (Zenodo record 7711810, MIT licence, 94.7 MB): EuroSAT_RGB.zip unzips to a folder EuroSAT_RGB with the 10 class folders.
# On your own machine: download it from https://zenodo.org/records/7711810 and set DATA_DIR (or the EUROSAT_DIR variable).
# On Colab the next lines download and unzip it for you.
NB_DIR = Path("/content/repo/experiments") if ON_COLAB else Path.cwd()
DATA_DIR = Path(os.environ.get("EUROSAT_DIR", NB_DIR / ".." / ".." / "data" / "eurosat" / "EuroSAT_RGB"))   # change this path on your machine
if not DATA_DIR.is_dir():
    if ON_COLAB:
        import urllib.request, zipfile
        zip_path = DATA_DIR.parent / "EuroSAT_RGB.zip"
        DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
        print("downloading EuroSAT_RGB.zip from Zenodo (94.7 MB) to", zip_path, flush=True)
        urllib.request.urlretrieve("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip", zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_DIR.parent)
        print("unzipped into", DATA_DIR, flush=True)
    else:
        raise SystemExit(f"EuroSAT not found at {DATA_DIR}: download EuroSAT_RGB.zip (link above), unzip it, set EUROSAT_DIR to the folder with the 10 class folders.")
CACHE = DATA_DIR.parent / "eurosat_u8.pt"      # one-file cache of all pixels, as in Chapters 4 and 5

def read_tiles(per_class=None):
    """uint8 tiles N x 3 x 64 x 64 and labels, same order as torchwheel.load_eurosat, with a line per class while reading."""
    if CACHE.exists():
        return load_eurosat(DATA_DIR, cache=CACHE, per_class=per_class)
    root, xs, ys, t0 = find_image_root(DATA_DIR), [], [], time.time()
    print("first run: reading the JPEG files (about a minute for all 27,000), the cache comes after", flush=True)
    for ci, c in enumerate(CLASSES):
        files = sorted((root / c).glob("*.jpg"), key=lambda p: p.name)[:per_class]
        for f in files:
            xs.append(np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8))
            ys.append(ci)
        print(f"  {c:22s} {len(files):5d} tiles   {time.time() - t0:4.0f} s", flush=True)
    X = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()
    Y = torch.tensor(ys, dtype=torch.int64)
    if per_class is None:
        torch.save({"x": X, "y": Y}, CACHE)
    return X, Y
'''

SPLIT = '''
X_u8, Y = read_tiles(per_class=100 if SMOKE else None)         # SMOKE: 100 tiles per class
sp = stratified_split(Y)                                        # 80/10/10 per class, seed 0: the split of Chapters 4 and 5
tr, va, te = (torch.tensor(sp[k]) for k in ("train", "val", "test"))
mean, std = channel_stats(X_u8[tr])                             # TRAIN tiles only
print("tiles", tuple(X_u8.shape), "| train / val / test", len(tr), len(va), len(te))
print("train mean", [round(float(v), 4) for v in mean], "std", [round(float(v), 4) for v in std])
'''

TRAINER = '''
class DotTrainer(Trainer):
    """The course Trainer, plus one dot per epoch, so the screen shows life during a run."""
    def _log_epoch(self, ep, train_loss, v, gnorms, diverged=False):
        super()._log_epoch(ep, train_loss, v, gnorms, diverged)
        print(".", end="", flush=True)

def train_run(model_fn, seed, x_u8, y, mean, std, val_idx, lr=1e-3, epochs=EPOCHS, batch=512, name="run", log_path=None):
    """One training run. Seed first, then the model (Ch7 pitfall). Returns the trainer and its result dict."""
    ld = TensorBatches(x_u8, y, mean, std, batch, shuffle=True, device=DEVICE, seed=seed)
    val = TensorBatches(X_u8[val_idx], Y[val_idx], mean, std, 1024, device=DEVICE)
    cfg = TrainConfig(name=name, epochs=epochs, opt="adamw", lr=lr, seed=seed)
    seed_everything(seed)
    tr_ = DotTrainer(model_fn(), cfg, device=DEVICE, log_path=log_path)
    res = tr_.fit(ld, val)
    return tr_, res

def acc_on(trainer, idx, mean, std):
    """Accuracy of a trained model on the tiles `idx` (normalised with the given mean/std)."""
    ld = TensorBatches(X_u8[idx], Y[idx], mean, std, 1024, device=DEVICE)
    return trainer.evaluate(ld)["acc"]

def pct(v):
    return f"{100 * v:.2f}"
'''
