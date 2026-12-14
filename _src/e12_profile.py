"""Source of repo/experiments/e12_profile.ipynb - Experiment 12: profile, loader, mixed precision, compile, checkpoint, transfer memory.
Build: py -3.12 repo/_src/e12_profile.py   (also writes e_runs/e12_profile_in.ipynb = helper cell + these cells)"""
import json
from pathlib import Path

from nb import NB
from e_common import SETUP, DATA, SPLIT

n = NB()
n.md("""
# Experiment 12: where the time and the memory go

**Purpose.** One measurement run that gives the numbers for Chapter 12 (profiling, data loading, mixed precision, `torch.compile`, checkpoints) and the memory numbers for Chapter 11 (transfer strategies). Every number is printed and also saved to `e12_results.json`; the last cell prints the whole file as one JSON blob.

**Parts.**
- A: where one training epoch of `ConvNeXtMini` goes on EuroSAT with a real `DataLoader` that decodes the JPEG files each time: wait for the batch, host to device copy, forward, backward, optimizer step.
- B: the same loop with `num_workers` 0, 2, 4 and `pin_memory` off/on, against the in-memory uint8 tensor path (all tiles on the GPU).
- C: float32 against float16 autocast with `GradScaler`: step time and peak memory, for `ConvNeXtMini` (64x64, batch 256) and torchvision `convnext_tiny` (224x224, batch 64); a float16 underflow demo.
- D: `torch.compile`: compile time of the first step, steady step time against eager, output check.
- E: checkpoint sizes and save/load times.
- F: peak memory and step time for four transfer strategies on `convnext_tiny` + a new 10-class head: probe, last stage, full fine-tune, LoRA rank 8.

**Method.** `torch.accelerator.synchronize()` before every clock read on the GPU, warm-up steps first, medians over many steps with min/max printed. Stage timing puts a `synchronize` between stages, which makes each step a little slower than an unsynchronised one: the stage split is exact, the total is an upper bound.

**Time.** Under 15 minutes on a Colab T4 (the first run also downloads and caches EuroSAT). Without a CUDA GPU the notebook runs in SMOKE mode (tiny sizes, CPU) to check the code; those numbers mean nothing. Force SMOKE with the environment variable `TW_DEVICE=cpu`.
""")
n.code(SETUP)
n.code("""
import copy, platform, statistics as st
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision.io import decode_image, ImageReadMode
from torchvision.models import convnext_tiny
from torchvision.transforms import v2
from torchwheel.models import ConvNeXtMini

HAS_GPU = DEVICE.type == "cuda"
PC = time.perf_counter
def sync():
    if DEVICE.type != "cpu":
        torch.accelerator.synchronize()                    # the GPU has finished everything queued before we read the clock

def ms(v):
    return 1000.0 * v

def summ(xs):
    # summary of a list of seconds, in milliseconds
    xs = sorted(xs)
    return {"n": len(xs), "median_ms": round(ms(st.median(xs)), 3), "mean_ms": round(ms(st.fmean(xs)), 3),
            "min_ms": round(ms(xs[0]), 3), "max_ms": round(ms(xs[-1]), 3)}

def reset_peak():
    if HAS_GPU:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
def peak_mib():
    return round(torch.cuda.max_memory_allocated() / 2**20, 1) if HAS_GPU else None

R = {"torch": torch.__version__, "torchvision": torchvision.__version__, "python": platform.python_version(),
     "gpu": torch.cuda.get_device_name(0) if HAS_GPU else None, "cpu_count": os.cpu_count(), "smoke": SMOKE,
     "bf16_native": bool(torch.cuda.is_bf16_supported(including_emulation=False)) if HAS_GPU else None,
     "elapsed_s": {}}
def save_results():
    Path("e12_results.json").write_text(json.dumps(R, indent=1))
T_PARTS = {}
def part_start(name):
    T_PARTS[name] = time.time()
def part_end(name):
    R["elapsed_s"][name] = round(time.time() - T_PARTS[name], 1); save_results()
    print(f"--- part {name} took {R['elapsed_s'][name]} s", flush=True)

print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| GPU", R["gpu"], "| os.cpu_count()", os.cpu_count())
print("bf16 natively supported on this card:", R["bf16_native"])
BATCH = 32 if SMOKE else 256
""")
n.md("## Data: tiles in memory (for the statistics and the GPU path) and the JPEG file list (for the real loader)")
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
print(len(tr_files), "train JPEG files, e.g.", tr_files[0])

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

ds = JpegDS(tr_files, tr_lab, mean, std)
t0 = PC(); _ = [ds[i] for i in range(200)]; dt = (PC() - t0) / 200
print(f"decode + transform of one tile: {1e6 * dt:.0f} us (single core, 200 tiles)")
R["decode_us_per_tile"] = round(1e6 * dt, 1)
""")
n.code("""
STAGES = ["wait", "h2d", "fwd", "bwd", "opt"]

def make_model():
    seed_everything(0)
    return ConvNeXtMini().to(DEVICE).train()

def run_steps(loader, model, opt, n_warm, n_meas, nonblock=False):
    # one training loop with a synchronize between stages; returns the per-step stage times (seconds) of the measured steps
    it = iter(loader)
    out = {k: [] for k in STAGES}
    for i in range(n_warm + n_meas):
        sync(); t0 = PC()
        try:
            x, y = next(it)                                # wait: the loader prepares the next batch
        except StopIteration:
            break
        sync(); t1 = PC()
        x = x.to(DEVICE, non_blocking=nonblock); y = y.to(DEVICE, non_blocking=nonblock)   # host -> device copy
        sync(); t2 = PC()
        loss = F.cross_entropy(model(x), y)                # forward
        sync(); t3 = PC()
        opt.zero_grad(set_to_none=True); loss.backward()   # backward
        sync(); t4 = PC()
        opt.step()                                         # optimizer step
        sync(); t5 = PC()
        if i >= n_warm:
            for k, a, b in zip(STAGES, (t0, t1, t2, t3, t4), (t1, t2, t3, t4, t5)):
                out[k].append(b - a)
    return out

def report(tag, out, steps_per_epoch):
    tot = [sum(v) for v in zip(*[out[k] for k in STAGES])]
    mean_stage = {k: st.fmean(out[k]) for k in STAGES}
    step = sum(mean_stage.values())
    r = {"steps_measured": len(tot), "step_total": summ(tot), "stage_mean_ms": {k: round(ms(v), 3) for k, v in mean_stage.items()},
         "stage_median_ms": {k: round(ms(st.median(out[k])), 3) for k in STAGES},
         "stage_pct_of_step": {k: round(100 * v / step, 1) for k, v in mean_stage.items()},
         "gpu_waits_for_data_pct": round(100 * mean_stage["wait"] / step, 1),
         "gpu_waits_for_data_and_copy_pct": round(100 * (mean_stage["wait"] + mean_stage["h2d"]) / step, 1),
         "steps_per_epoch": steps_per_epoch, "epoch_s_estimate": round(steps_per_epoch * step, 2)}
    print(f"[{tag}] {len(tot)} steps | step {ms(step):.1f} ms (median {r['step_total']['median_ms']:.1f}, min {r['step_total']['min_ms']:.1f}, max {r['step_total']['max_ms']:.1f})")
    print("   " + " | ".join(f"{k} {r['stage_mean_ms'][k]:.1f} ms = {r['stage_pct_of_step'][k]:.1f}%" for k in STAGES))
    print(f"   GPU waits for data: {r['gpu_waits_for_data_pct']}% of the step ({r['gpu_waits_for_data_and_copy_pct']}% with the copy) | epoch estimate = {steps_per_epoch} steps x {ms(step):.1f} ms = {steps_per_epoch * step:.2f} s", flush=True)
    return r

def flip_aug(x, g):
    # the same random flip as JpegDS, per sample, on the GPU tensor
    flip = (torch.rand(len(x), generator=g) < 0.5).to(x.device)
    return torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
""")
n.md("""
## Part A: where one epoch goes (Lesson 12.1)

`DataLoader(num_workers=0)` over the JPEG files, the default a learner writes first. One full epoch of the train split: 21,600 tiles, batch 256, AdamW, `ConvNeXtMini`. The model is warmed up first (a few steps on in-memory tiles) so that the first measured step is not the cuDNN search. Formula: **epoch time = steps per epoch x (wait + copy + forward + backward + optimizer step)**.
""")
n.code("""
part_start("A")
model = make_model(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
warm = TensorBatches(X_u8[tr], Y[tr], mean, std, BATCH, shuffle=True, device=DEVICE, augment=flip_aug, drop_last=True)
run_steps(warm, model, opt, 0, 5)                                         # warm-up: CUDA context, kernel selection

dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)
spe = len(dl)
outA = run_steps(dl, model, opt, 0, spe)                                  # the full epoch, every step timed
R["A_epoch_breakdown"] = report(f"A: num_workers=0, pin off, batch {BATCH}, full epoch of {len(tr_files)} tiles", outA, spe)
R["A_epoch_breakdown"]["note"] = f"full epoch measured ({spe} steps of {BATCH}, drop_last); the estimate formula = steps x mean step"
print(f"formula: epoch = {len(tr_files)} tiles / {BATCH} = {spe} steps; each step = wait + h2d + fwd + bwd + opt")
part_end("A")
""")
n.md("""
## Part B: loader fixes (Lesson 12.2)

`num_workers` 0, 2, 4 times `pin_memory` off/on (pinned batches are copied with `non_blocking=True`), a slice of steps each (3 warm-up steps, which also start the workers, then the timed steps). The reference is the in-memory path: all train tiles as uint8 on the GPU, normalised and flipped on the GPU, as in Chapters 4 and 5. Colab has 2 vCPUs, so 4 workers cannot all run at once: the table shows what that does.
""")
n.code("""
part_start("B")
NW = [0, 2, 4]
if SMOKE and os.name == "nt":
    NW = [0]                                              # Windows spawns workers and cannot pickle a notebook class: SMOKE checks the code path with 0 workers only
    print("SMOKE on Windows: only num_workers=0 here (the T4 run does all of 0, 2, 4)")
N_WARM, N_MEAS = (1, 4) if SMOKE else (3, 30)
print("os.cpu_count() =", os.cpu_count(), "| slice =", N_MEAS, "steps after", N_WARM, "warm-up steps")
R["B_loader"] = {}
for pin in (False, True):
    for nw in NW:
        model = make_model(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        dlb = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=nw, pin_memory=pin and HAS_GPU, drop_last=True)
        out = run_steps(dlb, model, opt, N_WARM, N_MEAS, nonblock=pin and HAS_GPU)
        r = report(f"B: workers={nw}, pin={pin}", out, spe)
        r["slice_time_s"] = round(sum(sum(v) for v in zip(*[out[k] for k in STAGES])), 3)
        R["B_loader"][f"workers{nw}_pin{int(pin)}"] = r
        del dlb
# the fastest reference: uint8 tensor on the device
model = make_model(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
gl = TensorBatches(X_u8[tr], Y[tr], mean, std, BATCH, shuffle=True, device=DEVICE, augment=flip_aug, drop_last=True)
out = run_steps(gl, model, opt, N_WARM, N_MEAS)
r = report("B: in-memory uint8 tensor on the device", out, spe)
r["slice_time_s"] = round(sum(sum(v) for v in zip(*[out[k] for k in STAGES])), 3)
R["B_loader"]["gpu_tensor"] = r
print("")
print(f"{'config':24s} {'step ms':>8s} {'data wait %':>12s} {'epoch est s':>12s}")
for k, v in R["B_loader"].items():
    print(f"{k:24s} {v['step_total']['mean_ms']:8.1f} {v['gpu_waits_for_data_pct']:12.1f} {v['epoch_s_estimate']:12.2f}")
part_end("B")
""")
n.md("""
## Part C: mixed precision (Lesson 12.3)

One training step (forward, backward, optimizer step) in float32 and under `torch.autocast` float16 with `torch.amp.GradScaler`. Random input, because the step time does not depend on the pixel values. Peak memory is `torch.cuda.max_memory_allocated` after the steps, with weights, gradients and optimizer state included. In SMOKE mode on CPU autocast and the scaler stay off (CPU bfloat16 autocast is extremely slow); only the code path is checked.
""")
n.code("""
part_start("C")
AMP_DT = torch.float16 if HAS_GPU else torch.bfloat16
def TV():
    return convnext_tiny(weights=None, num_classes=10)

def bench_step(make, shape, bs, amp, reps, warm=3, n_classes=10):
    seed_everything(0)
    reset_peak()
    m = make().to(DEVICE).train(); o = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randn(bs, *shape, device=DEVICE); y = torch.randint(0, n_classes, (bs,), device=DEVICE)
    sc = torch.amp.GradScaler(DEVICE.type, enabled=amp and HAS_GPU)
    def step():
        o.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE.type, dtype=AMP_DT, enabled=amp and HAS_GPU):   # SMOKE on CPU: bf16 autocast is 20-40x slower there, so it stays off
            loss = F.cross_entropy(m(x), y)
        sc.scale(loss).backward(); sc.step(o); sc.update()
    for _ in range(warm):
        step()
    sync(); ts = []
    for _ in range(reps):
        sync(); t0 = PC(); step(); sync(); ts.append(PC() - t0)
    r = summ(ts); r["peak_mib"] = peak_mib(); r["params"] = count_params(m)
    del m, o, x, y; return r

CASES = [("ConvNeXtMini 64x64 b%d" % BATCH, ConvNeXtMini, (3, 64, 64), BATCH, 5 if SMOKE else 30),
         ("convnext_tiny 224x224 b%d" % (2 if SMOKE else 64), TV, (3, 224, 224), 2 if SMOKE else 64, 3 if SMOKE else 12)]
R["C_amp"] = {}
for name, make, shape, bs, reps in CASES:
    rf = bench_step(make, shape, bs, False, reps)
    ra = bench_step(make, shape, bs, True, reps)
    R["C_amp"][name] = {"fp32": rf, "autocast_fp16": ra,
                        "speedup": round(rf["median_ms"] / ra["median_ms"], 2),
                        "memory_ratio": round(rf["peak_mib"] / ra["peak_mib"], 2) if HAS_GPU else None}
    print(f"{name}: fp32 {rf['median_ms']:.1f} ms [min {rf['min_ms']:.1f}, max {rf['max_ms']:.1f}], peak {rf['peak_mib']} MiB | "
          f"autocast {ra['median_ms']:.1f} ms [min {ra['min_ms']:.1f}, max {ra['max_ms']:.1f}], peak {ra['peak_mib']} MiB | speedup {R['C_amp'][name]['speedup']}x"
          + (f", memory {R['C_amp'][name]['memory_ratio']}x less" if HAS_GPU else ""), flush=True)
print("bf16 natively supported on this card:", R["bf16_native"], "(a T4 is Turing: no native bf16, so it uses float16 + GradScaler)")
""")
n.code("""
# the float16 range, with numbers
g = 1e-8                                                  # a typical small gradient value
fp16_min_sub = torch.finfo(torch.float16).tiny * 2 ** -10 # smallest positive float16 (subnormal)
demo = {"fp16_max": float(torch.finfo(torch.float16).max), "fp16_smallest_normal": float(torch.finfo(torch.float16).tiny),
        "fp16_smallest_subnormal": float(fp16_min_sub),
        "grad": g, "grad_as_fp16": float(torch.tensor(g).half()),
        "scale": 65536.0, "grad_x_scale_as_fp16": float((torch.tensor(g) * 65536.0).half()),
        "unscaled_back_in_fp32": float((torch.tensor(g) * 65536.0).half().float() / 65536.0),
        "overflow_70000_as_fp16": float(torch.tensor(70000.0).half())}
R["C_fp16_demo"] = demo
print(f"float16: largest {demo['fp16_max']:.0f}, smallest normal {demo['fp16_smallest_normal']:.3e}, smallest subnormal {demo['fp16_smallest_subnormal']:.3e}")
print(f"gradient {g:.0e} -> float16 -> {demo['grad_as_fp16']}   (underflow: the gradient is lost)")
print(f"gradient {g:.0e} x 65,536 = {g * 65536:.4e} -> float16 -> {demo['grad_x_scale_as_fp16']:.6e} -> divide by 65,536 in float32 -> {demo['unscaled_back_in_fp32']:.4e}   (kept)")
print(f"70000.0 -> float16 -> {demo['overflow_70000_as_fp16']}   (overflow: GradScaler sees inf, skips the step and halves the scale)")
assert demo["grad_as_fp16"] == 0.0 and demo["grad_x_scale_as_fp16"] > 0
part_end("C")
""")
n.md("""
## Part D: `torch.compile` (Lesson 12.4)

Compile time = the first training step of the compiled model (it includes tracing and kernel generation) minus a steady step. Steady time = median of the next steps. The check compares eager and compiled outputs on the same input and weights. If compilation fails on the card, the error type is printed and the run goes on. In SMOKE mode (CPU, maybe no C++ compiler) the backend is `aot_eager`, which only checks the code path.
""")
n.code("""
part_start("D")
import torch._dynamo
BACKEND = "inductor" if HAS_GPU else "aot_eager"
R["D_compile"] = {"backend": BACKEND}

def bench_compile(name, make, shape, bs, reps):
    seed_everything(0)
    torch._dynamo.reset()
    m = make().to(DEVICE).train(); sd0 = copy.deepcopy(m.state_dict())
    x = torch.randn(bs, *shape, device=DEVICE); y = torch.randint(0, 10, (bs,), device=DEVICE)
    def steps(mod, o, k):
        ts = []
        for _ in range(k):
            sync(); t0 = PC()
            o.zero_grad(set_to_none=True); F.cross_entropy(mod(x), y).backward(); o.step()
            sync(); ts.append(PC() - t0)
        return ts
    o1 = torch.optim.AdamW(m.parameters(), lr=1e-4)
    steps(m, o1, 3); eager = summ(steps(m, o1, reps))
    m2 = make().to(DEVICE).train(); m2.load_state_dict(sd0)
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-4)
    cm = torch.compile(m2, backend=BACKEND)
    first = steps(cm, o2, 1)[0]                                   # the first step compiles forward and backward
    steps(cm, o2, 2)
    comp = summ(steps(cm, o2, reps))
    m.load_state_dict(sd0); m2.load_state_dict(sd0)
    with torch.no_grad():
        a, b = m(x), cm(x)
    diff = float((a - b).abs().max())
    r = {"eager": eager, "compiled": comp, "first_step_s": round(first, 2), "compile_time_s_estimate": round(first - comp["median_ms"] / 1000, 2),
         "speedup": round(eager["median_ms"] / comp["median_ms"], 2), "max_abs_output_diff": diff,
         "outputs_match_atol1e-3": bool(torch.allclose(a, b, atol=1e-3, rtol=1e-3))}
    print(f"{name}: eager {eager['median_ms']:.1f} ms [{eager['min_ms']:.1f}, {eager['max_ms']:.1f}] | first compiled step {first:.1f} s | "
          f"compiled {comp['median_ms']:.1f} ms [{comp['min_ms']:.1f}, {comp['max_ms']:.1f}] | speedup {r['speedup']}x | max |diff| {diff:.2e} match={r['outputs_match_atol1e-3']}", flush=True)
    return r

for name, make, shape, bs, reps in [("ConvNeXtMini 64x64 b%d" % BATCH, ConvNeXtMini, (3, 64, 64), BATCH, 5 if SMOKE else 20),
                                    ("convnext_tiny 224x224 b%d" % (2 if SMOKE else 64), TV, (3, 224, 224), 2 if SMOKE else 64, 3 if SMOKE else 10)]:
    try:
        R["D_compile"][name] = bench_compile(name, make, shape, bs, reps)
    except Exception as e:
        print(f"{name}: torch.compile FAILED on this setup: {type(e).__name__}: {str(e)[:300]}")
        R["D_compile"][name] = {"error_type": type(e).__name__, "error": str(e)[:300]}
part_end("D")
""")
n.md("""
## Part E: checkpoint (Lesson 12.5)

`state_dict` of the model plus the AdamW state after a few steps (it holds two more tensors per parameter), saved with `torch.save`, read back with `torch.load(weights_only=True)`. Median of 5 saves and loads, to the local disk of the machine.
""")
n.code("""
part_start("E")
R["E_checkpoint"] = {}
def tensors_equal(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(tensors_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(tensors_equal(x, y) for x, y in zip(a, b))
    if torch.is_tensor(a):
        return torch.equal(a.cpu(), b.cpu())
    return a == b

for name, make, shape, bs in [("ConvNeXtMini", ConvNeXtMini, (3, 64, 64), 16), ("convnext_tiny", TV, (3, 224, 224), 2 if SMOKE else 8)]:
    seed_everything(0)
    m = make().to(DEVICE).train(); o = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randn(bs, *shape, device=DEVICE); y = torch.randint(0, 10, (bs,), device=DEVICE)
    for _ in range(2):
        o.zero_grad(); F.cross_entropy(m(x), y).backward(); o.step()
    ck = {"model": m.state_dict(), "optimizer": o.state_dict(), "step": 2}
    p_model, p_full = Path("e12_ckpt_model.pt"), Path("e12_ckpt_full.pt")
    ts_save, ts_load, ts_save_full, ts_load_full = [], [], [], []
    for _ in range(5):
        sync(); t0 = PC(); torch.save(m.state_dict(), p_model); ts_save.append(PC() - t0)
    for _ in range(5):
        sync(); t0 = PC(); torch.save(ck, p_full); ts_save_full.append(PC() - t0)
    for _ in range(5):
        t0 = PC(); back = torch.load(p_full, map_location="cpu", weights_only=True); ts_load_full.append(PC() - t0)
    for _ in range(5):
        t0 = PC(); torch.load(p_model, map_location="cpu", weights_only=True); ts_load.append(PC() - t0)
    ok_model = tensors_equal({k: v.cpu() for k, v in m.state_dict().items()}, back["model"])
    m3 = make().to(DEVICE); m3.load_state_dict(back["model"]); o3 = torch.optim.AdamW(m3.parameters(), lr=1e-4); o3.load_state_dict(back["optimizer"])
    npar = count_params(m)
    r = {"params": npar, "model_only_bytes": p_model.stat().st_size, "model_plus_optimizer_bytes": p_full.stat().st_size,
         "fp32_weights_bytes_formula_4N": 4 * npar, "adamw_state_bytes_formula_8N": 8 * npar,
         "save_model_only": summ(ts_save), "load_model_only": summ(ts_load), "save_model_plus_optimizer": summ(ts_save_full), "load_model_plus_optimizer": summ(ts_load_full),
         "weights_only_load_ok": True, "round_trip_identical": bool(ok_model), "optimizer_state_loaded": len(o3.state_dict()["state"]) == len(o.state_dict()["state"])}
    R["E_checkpoint"][name] = r
    print(f"{name}: {npar:,} params | model only {r['model_only_bytes']:,} B (4N = {4 * npar:,}) | model + AdamW {r['model_plus_optimizer_bytes']:,} B (about 12N = {12 * npar:,})")
    print(f"   save {r['save_model_only']['median_ms']:.1f} ms / load {r['load_model_only']['median_ms']:.1f} ms (model only) | save {r['save_model_plus_optimizer']['median_ms']:.1f} ms / load {r['load_model_plus_optimizer']['median_ms']:.1f} ms (model + optimizer)"
          f" | weights_only=True works, round trip identical: {ok_model}", flush=True)
    assert ok_model
    p_model.unlink(); p_full.unlink(); del m, o, m3, o3, back, ck
part_end("E")
""")
n.md("""
## Part F: memory of the transfer strategies (Lessons 11.2 to 11.4)

`convnext_tiny(weights=None)` with its last layer replaced by `Linear(768, 10)`, 224x224, batch 64, float32, AdamW. Four strategies: (1) probe: the backbone is frozen and its features come from a `no_grad` pass, only the head trains; (2) last stage + head (the last ConvNeXt stage and the head; the final LayerNorm stays frozen, as in lessons 11.1 and 11.3); (3) full fine-tune; (4) LoRA rank 8 on every `nn.Linear` inside the backbone (36 layers: the two 1x1 convolutions of each of the 18 blocks, written as `Linear`), plus the new head trained in full. The LoRA wrapper is `W x + (alpha / r) B A x` with `A` random, `B = 0` at the start, the base weights frozen. Each count of trainable parameters is asserted against a formula.
""")
n.code("""
part_start("F")
class LoRALinear(nn.Module):
    # y = W x + (alpha / r) * B (A x); W frozen; B starts at zero so the model starts exactly as the pretrained one
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

def add_lora(module, skip, r=8):
    n_wrapped = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child is not skip:
            setattr(module, name, LoRALinear(child, r)); n_wrapped += 1
        else:
            n_wrapped += add_lora(child, skip, r)
    return n_wrapped

# parameter-count formulas for convnext_tiny with a 10-class head
DIMS, DEPTHS, NC, RANK = (96, 192, 384, 768), (3, 3, 9, 3), 10, 8
block = lambda c: 8 * c * c + 58 * c                       # 7x7 depthwise (49c + c) + LN (2c) + two Linear (4c^2 + 4c, 4c^2 + c) + layer scale (c)
head = 768 * NC + NC
F_FORMULA = {
    "probe": head,
    "last_stage_head": DEPTHS[3] * block(768) + head,
    "full": (3 * 96 * 16 + 96 + 2 * 96)                    # stem conv 4x4 + LN
            + sum(2 * DIMS[i] + 4 * DIMS[i] * DIMS[i + 1] + DIMS[i + 1] for i in range(3))    # three downsamples: LN + conv 2x2
            + sum(DEPTHS[i] * block(DIMS[i]) for i in range(4)) + 2 * 768 + head,
    "lora_r8_plus_head": sum(DEPTHS[i] * RANK * (DIMS[i] + 4 * DIMS[i]) * 2 for i in range(4)) + head,
}
print("formula counts:", F_FORMULA)

def prepare(kind):
    seed_everything(0)
    m = TV()
    if kind == "lora_r8_plus_head":
        x0 = torch.randn(2, 3, 224, 224); m.eval()
        with torch.no_grad():
            before = m(x0)
        n_wr = add_lora(m, skip=m.classifier[2]); m.eval()
        with torch.no_grad():
            after = m(x0)
        assert n_wr == 36 and torch.allclose(before, after, atol=1e-6), (n_wr, float((before - after).abs().max()))   # B = 0: nothing changed yet
        print(f"   LoRA wrapped {n_wr} Linear layers; output unchanged at start (max diff {float((before - after).abs().max()):.1e})")
        for nme, p in m.named_parameters():
            p.requires_grad_(nme.endswith((".A", ".B")) or nme.startswith("classifier.2"))
    elif kind != "full":
        for p in m.parameters():
            p.requires_grad_(False)
        group = list(m.features[7].parameters()) + list(m.classifier[2].parameters()) if kind == "last_stage_head" else list(m.classifier[2].parameters())
        for p in group:
            p.requires_grad_(True)
    return m

BS_F = 2 if SMOKE else 64
R["F_transfer"] = {}
for kind in ["probe", "last_stage_head", "full", "lora_r8_plus_head"]:
    m = prepare(kind)
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad); n_all = sum(p.numel() for p in m.parameters())
    assert n_train == F_FORMULA[kind], (kind, n_train, F_FORMULA[kind])
    reset_peak()
    m = m.to(DEVICE).train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    x = torch.randn(BS_F, 3, 224, 224, device=DEVICE); y = torch.randint(0, NC, (BS_F,), device=DEVICE)
    backbone = nn.Sequential(m.features, m.avgpool, m.classifier[0], m.classifier[1])
    def step():
        opt.zero_grad(set_to_none=True)
        if kind == "probe":
            with torch.no_grad():
                f = backbone(x)                            # frozen backbone: no graph, no activations kept
            loss = F.cross_entropy(m.classifier[2](f), y)
        else:
            loss = F.cross_entropy(m(x), y)
        loss.backward(); opt.step()
    for _ in range(3):
        step()
    sync(); ts = []
    for _ in range(3 if SMOKE else 10):
        sync(); t0 = PC(); step(); sync(); ts.append(PC() - t0)
    r = summ(ts); r.update({"trainable_params": n_train, "formula_params": F_FORMULA[kind], "all_params": n_all, "trainable_pct": round(100 * n_train / n_all, 3),
                            "peak_mib": peak_mib(), "weights_mib": round(4 * n_all / 2**20, 1)})
    R["F_transfer"][kind] = r
    print(f"{kind:18s} trainable {n_train:>11,} of {n_all:,} ({r['trainable_pct']}%) = formula OK | step {r['median_ms']:.1f} ms [{r['min_ms']:.1f}, {r['max_ms']:.1f}] | peak {r['peak_mib']} MiB (weights alone {r['weights_mib']} MiB)", flush=True)
    del m, opt, x, y, backbone
part_end("F")
""")
n.md("## All results")
n.code("""
R["total_elapsed_s"] = round(sum(R["elapsed_s"].values()), 1)
save_results()
print("elapsed per part (s):", R["elapsed_s"], "| total", R["total_elapsed_s"])
print("=== e12_results.json ===")
print(json.dumps(R, indent=1))
""")
out = Path(__file__).resolve().parents[1] / "experiments" / "e12_profile.ipynb"
n.save(out)

# the exec copy: the same cells behind the helper cell of e_runs/e1_7_in.ipynb (copied verbatim)
runs = Path(__file__).resolve().parents[2] / "e_runs"
ref = json.loads((runs / "e1_7_in.ipynb").read_text(encoding="utf-8"))
nb = json.loads(out.read_text(encoding="utf-8"))
nb["cells"].insert(0, ref["cells"][0])
nb["metadata"] = ref["metadata"]
(runs / "e12_profile_in.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("ok", len(n.cells), "cells")
