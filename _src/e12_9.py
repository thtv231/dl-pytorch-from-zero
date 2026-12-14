"""Source of repo/experiments/e12_9.ipynb - Experiment 12.9: halve the epoch time, one fix at a time.
Build: py -3.12 repo/_src/e12_9.py   (also writes e_runs/e12_9_in.ipynb = helper cell + these cells)"""
import json
from pathlib import Path

from nb import NB
from e_common import SETUP, DATA, SPLIT

n = NB()
n.md("""
# Experiment 12.9: halve the epoch time

**Question.** Starting from the measured baseline of Experiment 12 (ConvNeXtMini, batch 256, a `DataLoader` that decodes the JPEG files, `num_workers=0`: 285.7 ms per step, 84 steps = 24.0 s per epoch on the T4), can the Chapter 12 fixes halve the epoch time, and does the accuracy stay the same?

**Method.** Seven rows, each one change added to the row above (cumulative):
0. baseline (the Experiment 12 setup, fp32, eager, `num_workers=0`);
1. `+ num_workers=2, pin_memory=True`;
2. `+ non_blocking=True` copies;
3. `+ AMP`: fp16 autocast with `GradScaler`;
4. `+ channels_last` (model and input);
5. `+ torch.compile` (the compile time is reported separately);
6. `+ data already decoded as uint8 on the GPU` (no JPEG decoding, no DataLoader; normalisation and the random flip on the GPU).

**Measurement.** One *epoch* = the 84 full batches of 256 of the 21,600 train tiles (`drop_last`), wall clock from the first `next()` to a `synchronize()` after the last step, so worker start-up and everything else a real epoch pays for is inside. Each row trains the same model from the same seed (0) for **4 epochs**: epoch 1 is the warm-up (CUDA start-up, cuDNN choice, worker start, and for row 5 the compilation) and is not counted; epochs 2-4 are timed and the **median of the 3** is the row's epoch time. The 4 epochs are also the fixed short training for accuracy: val accuracy (2,700 tiles, the course split) after those 4 epochs, **1 seed**, to show that the accuracy did not change; one seed cannot resolve differences of a few tenths of a point, so read it as a sanity check, not a ranking. Optimiser: AdamW, constant learning rate 1e-3, as in Experiment 12; the data order and the random flips are seeded but not identical across rows (workers draw their own flips).

**Time.** About 10 minutes on a Colab T4 including the first EuroSAT download. Off a CUDA GPU the first cell switches to a tiny SMOKE version (few steps per epoch, 1 timed epoch; AMP and `torch.compile` are skipped) that only checks the code.
""")
n.code(SETUP)
n.code("""
import itertools, platform
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.io import decode_image, ImageReadMode
from torchvision.transforms import v2
from torchwheel.models import ConvNeXtMini

HAS_GPU = DEVICE.type == "cuda"
PC = time.perf_counter
def sync():
    if DEVICE.type != "cpu":
        torch.accelerator.synchronize()                    # the GPU has finished everything queued before we read the clock
BATCH = 16 if SMOKE else 256
STEP_CAP = 6 if SMOKE else None                            # SMOKE: only a few steps per epoch
N_TIMED = 1 if SMOKE else 3                                # timed epochs after the 1 warm-up epoch
REF = {"source": "e_runs/e12_results.json, part A (workers 0, per-stage synchronize)", "step_ms_mean": 285.679, "steps_per_epoch": 84, "epoch_s": 24.0}
print("reference from Experiment 12:", REF)
""")
n.code(DATA)
n.code(SPLIT)
n.code("""
# the JPEG files in the SAME order as the tiles above (class by class, sorted by file name), so the split indices apply to both
root = find_image_root(DATA_DIR)
FILES, FLAB = [], []
for ci, c in enumerate(CLASSES):
    fs = sorted((root / c).glob("*.jpg"), key=lambda p: p.name)[:(100 if SMOKE else None)]
    FILES += [str(f) for f in fs]; FLAB += [ci] * len(fs)
assert len(FILES) == len(X_u8) and torch.tensor(FLAB).equal(Y)
tr_files = [FILES[i] for i in tr.tolist()]; tr_lab = Y[tr].tolist()

class JpegDS(Dataset):
    # decodes the JPEG file on every access (what a real image dataset does), then ToDtype + Normalize + a random horizontal flip
    def __init__(self, files, labels, mean, std):
        self.files, self.labels = files, labels
        self.tf = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean.tolist(), std.tolist())])
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        img = decode_image(self.files[i], mode=ImageReadMode.RGB)       # uint8 3 x 64 x 64, decoded now
        if torch.rand(1).item() < 0.5:
            img = img.flip(-1)
        return self.tf(img), self.labels[i]

def flip_aug(x, g):
    # the same random flip as JpegDS, per sample, on the GPU tensor
    flip = (torch.rand(len(x), generator=g) < 0.5).to(x.device)
    return torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)

ds = JpegDS(tr_files, tr_lab, mean, std)
VAL = TensorBatches(X_u8[va], Y[va], mean, std, 512, device=DEVICE)
print(len(tr_files), "train JPEG files,", len(ds) // BATCH, "steps of", BATCH, "per epoch | val tiles", len(va))
""")
n.code("""
# the seven rows: each adds ONE change to the row above
ROWS = [
    dict(key="0_baseline",    name="baseline: workers 0, fp32, eager",      workers=0, pin=False, nonblock=False, amp=False, cl=False, comp=False, gpu_data=False),
]
def add(key, name, **change):
    ROWS.append({**{k: v for k, v in ROWS[-1].items() if k not in ("key", "name")}, **change, "key": key, "name": name})
add("1_workers",   "+ num_workers=2, pin_memory",   workers=2, pin=True)
add("2_nonblock",  "+ non_blocking copies",         nonblock=True)
add("3_amp",       "+ AMP fp16 + GradScaler",       amp=True)
add("4_channels",  "+ channels_last",               cl=True)
add("5_compile",   "+ torch.compile",               comp=True)
add("6_gpu_data",  "+ uint8 data on the GPU",       gpu_data=True)

WIN_SPAWN = SMOKE and os.name == "nt"                      # Windows spawns workers and cannot pickle a notebook class: SMOKE uses 0 workers there
if WIN_SPAWN:
    print("SMOKE on Windows: num_workers forced to 0 (the T4 run uses 2)")

def run_row(cfg, seed=0):
    # 4 epochs of one configuration; returns the epoch times and the val accuracy after the 4 epochs
    amp = cfg["amp"] and HAS_GPU
    comp = cfg["comp"] and HAS_GPU
    seed_everything(seed)                                  # seed first, then the model (Chapter 7 pitfall)
    model = ConvNeXtMini().to(DEVICE).train()
    if cfg["cl"]:
        model = model.to(memory_format=torch.channels_last)
    run = torch.compile(model) if comp else model          # `model` shares the weights: it is used for the evaluation
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    nw = 0 if WIN_SPAWN else cfg["workers"]
    if cfg["gpu_data"]:
        loader = TensorBatches(X_u8[tr], Y[tr], mean, std, BATCH, shuffle=True, device=DEVICE, augment=flip_aug, drop_last=True, seed=seed)
        make_iter = lambda: iter(loader)
    else:
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=nw, pin_memory=cfg["pin"] and HAS_GPU, drop_last=True)
        make_iter = lambda: iter(dl)                       # a fresh iterator per epoch: the worker start-up is part of the epoch
    times, first_step = [], None
    for ep in range(1 + N_TIMED):
        sync(); t0 = PC()
        for i, (x, y) in enumerate(itertools.islice(make_iter(), STEP_CAP)):
            ts = PC()
            nb = cfg["nonblock"] and HAS_GPU
            x = x.to(DEVICE, non_blocking=nb); y = y.to(DEVICE, non_blocking=nb)
            if cfg["cl"]:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(run(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if ep == 0 and i == 0:
                sync(); first_step = PC() - ts + 0.0       # the first step of the warm-up epoch (for torch.compile this is the compile)
        sync(); times.append(PC() - t0)
        print(f"  epoch {ep + 1}{' (warm-up)' if ep == 0 else ''}: {times[-1]:.2f} s  loss {loss.item():.3f}", flush=True)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        correct = tot = 0
        for xv, yv in VAL:
            if cfg["cl"]:
                xv = xv.contiguous(memory_format=torch.channels_last)
            correct += (model(xv).argmax(1) == yv).sum().item(); tot += len(yv)
    return dict(epoch_times_s=times, warmup_s=times[0], epoch_s=statistics.median(times[1:]), first_step_s=first_step, val_acc=correct / tot,
                steps_per_epoch=STEP_CAP or len(ds) // BATCH)
""")
n.code("""
T_ALL = time.time()
RESULTS = {}
for cfg in ROWS:
    print(f"== {cfg['key']}: {cfg['name']}", flush=True)
    if cfg["key"] == "5_compile" and not HAS_GPU:
        RESULTS[cfg["key"]] = dict(name=cfg["name"], skipped="torch.compile is skipped off the GPU (SMOKE)")
        print("  skipped (SMOKE: no GPU)"); continue
    try:
        r = run_row(cfg)
    except Exception as e:                                 # e.g. a compile failure: report it, keep the other rows
        print(f"  FAILED: {type(e).__name__}: {str(e)[:300]}")
        RESULTS[cfg["key"]] = dict(name=cfg["name"], error=f"{type(e).__name__}: {str(e)[:300]}"); continue
    r["name"] = cfg["name"]; r["config"] = {k: v for k, v in cfg.items() if k not in ("key", "name")}
    if cfg["comp"]:
        r["compile_time_s"] = r["warmup_s"] - r["epoch_s"]  # the warm-up epoch minus a steady epoch: what compiling cost
    RESULTS[cfg["key"]] = r
    print(f"  -> epoch {r['epoch_s']:.2f} s (median of {N_TIMED}), val acc {100 * r['val_acc']:.2f} %  [{(time.time() - T_ALL) / 60:.1f} min elapsed]", flush=True)
""")
n.code("""
base = RESULTS["0_baseline"]["epoch_s"]
last_ok = [k for k, v in RESULTS.items() if "epoch_s" in v][-1]
print(f"{'row':34s} {'epoch s':>8} {'ms/step':>8} {'speed-up':>9} {'val acc %':>10}   notes")
for k, v in RESULTS.items():
    if "epoch_s" not in v:
        print(f"{v['name']:34s} {'-':>8} {'-':>8} {'-':>9} {'-':>10}   {v.get('skipped') or v.get('error')}"); continue
    v["speedup_vs_baseline"] = base / v["epoch_s"]
    v["ms_per_step"] = 1000 * v["epoch_s"] / v["steps_per_epoch"]
    note = f"compile {v['compile_time_s']:.1f} s, paid once (first epoch {v['warmup_s']:.1f} s)" if "compile_time_s" in v else ""
    print(f"{v['name']:34s} {v['epoch_s']:>8.2f} {v['ms_per_step']:>8.1f} {v['speedup_vs_baseline']:>8.2f}x {100 * v['val_acc']:>10.2f}   {note}")
print(f"\\nreference, Experiment 12 part A: {REF['step_ms_mean']} ms/step x {REF['steps_per_epoch']} steps = {REF['epoch_s']} s per epoch")
accs = [100 * v["val_acc"] for v in RESULTS.values() if "val_acc" in v]
half = [v["name"] for v in RESULTS.values() if "epoch_s" in v and v["epoch_s"] <= base / 2]
if SMOKE:
    ANSWER = "SMOKE mode: a few steps on a CPU, these numbers are NOT results."
else:
    ANSWER = (f"Halved? {'YES' if half else 'NO'}: first row at or under half the baseline ({base / 2:.1f} s): " + (half[0] if half else "none")
              + f". Best row: {RESULTS[last_ok]['name']} at {RESULTS[last_ok]['epoch_s']:.2f} s = {RESULTS[last_ok]['speedup_vs_baseline']:.2f}x. "
              + f"Val accuracy after 4 epochs, 1 seed: min {min(accs):.2f} %, max {max(accs):.2f} % (spread {max(accs) - min(accs):.2f} points).")
print("\\nANSWER:", ANSWER)
OUT = dict(epochs_per_row="1 warm-up + %d timed (median)" % N_TIMED, batch=BATCH, optimizer="AdamW lr 1e-3 constant", seed=0, smoke=SMOKE, reference=REF,
           total_minutes=(time.time() - T_ALL) / 60, device=str(DEVICE), gpu=torch.cuda.get_device_name(0) if HAS_GPU else None,
           torch=torch.__version__, cpu_count=os.cpu_count(), rows=RESULTS, answer=ANSWER)
RESULTS_DIR = NB_DIR / "results"; RESULTS_DIR.mkdir(exist_ok=True)
path = RESULTS_DIR / ("e12_9_smoke.json" if SMOKE else "e12_9.json")
path.write_text(json.dumps(OUT, indent=1))
print("saved", path, "| total", f"{OUT['total_minutes']:.1f} min")
print(json.dumps(OUT, indent=1))
""")
n.md("""
## What this means

Read the ANSWER line and the table together. Each row shows what ONE change adds on top of the rows above it, so the gaps between neighbouring rows are the value of that fix on this machine (a T4 with 2 CPU cores): the first row removes the time the GPU waits for the JPEG decoder, the next ones shrink the GPU's own work, and the last row removes the decoder altogether. The accuracy column is one seed after 4 epochs: it shows that nothing broke, not which row is more accurate. `torch.compile` costs its compile time once, in the first epoch, so it pays only if the run is long enough; the table gives both numbers.
""")
out = Path(__file__).resolve().parents[1] / "experiments" / "e12_9.ipynb"
n.save(out)
runs = Path(__file__).resolve().parents[2] / "e_runs"
ref = json.loads((runs / "e9_9_in.ipynb").read_text(encoding="utf-8"))
nb = json.loads(out.read_text(encoding="utf-8"))
nb["cells"].insert(0, ref["cells"][0])
nb["metadata"] = ref["metadata"]
(runs / "e12_9_in.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("ok", len(n.cells), "cells")
