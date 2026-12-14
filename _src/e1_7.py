"""Source of repo/experiments/e1_7.ipynb — Experiment 1.7: CPU vs GPU timing. Build: py -3.12 repo/_src/e1_7.py"""
from pathlib import Path

from nb import NB
from e_common import SETUP, DATA, SPLIT

n = NB()
n.md("""
# Experiment 1.7: How much faster is a GPU, really?

**Question.** Lesson 1.7 timed one matrix multiplication on the CPU and on the GPU. One number from one size says little. Here we time several sizes and data types with the care Lesson 1.5 asked for (warm-up, `synchronize`, many repetitions), and then time what we actually care about: one training epoch of the Chapter 5 MLP.

**Setup.**
- Matrix multiplication of two square matrices, sizes 64, 256, 1024 and 4096, in float32 on the CPU and the GPU; on the GPU also float16 (and bfloat16 where the card supports it natively). Each case: 3 warm-up multiplications, then 20 timed repetitions, each one ending with a `synchronize` so the GPU has really finished. We report the median and the spread (min and max).
- One training epoch of `MLP(hidden=(256,))` (3.1 million parameters, batch 512, AdamW) on the EuroSAT train tiles. The CPU is slow, so it runs a fixed random subset of 2,048 tiles, and we scale its time per tile to the full 21,600-tile epoch. The GPU runs the same subset (for a like-for-like ratio) and the full epoch. Three repetitions each, median reported, after a warm-up run.

**What counts as real.** There is no seed here: the noise is the run-to-run spread of the timings. We call a ratio real when the two spreads do not overlap, that is, when even the slowest GPU repetition beats the fastest CPU repetition (or the reverse). The table prints this check next to each ratio.

**Time.** About 3 to 4 minutes on a Colab T4: the CPU float32 4096 case dominates (20 repetitions of a 137 GFLOP product on 2 vCPUs), plus the first-time EuroSAT download for the epoch part. Without a CUDA GPU the first cell runs a tiny SMOKE version (CPU only, small sizes, 5 repetitions) to check the code; its numbers mean nothing.
""")
n.code(SETUP)
n.code("""
print("CPU threads used by PyTorch:", torch.get_num_threads(), "| CPU cores seen:", os.cpu_count())
HAS_GPU = DEVICE.type != "cpu"
CPU = torch.device("cpu")
SIZES = [64, 256, 1024] if SMOKE else [64, 256, 1024, 4096]
REPS, WARMUP = (5, 2) if SMOKE else (20, 3)
GPU_DTYPES = [torch.float32, torch.float16]
if HAS_GPU and DEVICE.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
    GPU_DTYPES.append(torch.bfloat16)                  # only if the card has native bf16 (a T4 does not)
print("sizes", SIZES, "| reps", REPS, "| GPU dtypes", [str(d).replace("torch.", "") for d in GPU_DTYPES] if HAS_GPU else "(no GPU)")
""")
n.md("## Part 1: one matrix multiplication")
n.code("""
def sync(dev):
    if dev.type != "cpu":
        torch.accelerator.synchronize()                # wait until the GPU has finished everything queued

def time_matmul(dev, size, dtype, reps=REPS, warmup=WARMUP):
    a = torch.randn(size, size, device=dev, dtype=dtype)
    b = torch.randn(size, size, device=dev, dtype=dtype)
    for _ in range(warmup):                            # warm-up: kernel choice, caches, thread pool
        a @ b
    sync(dev)
    ts = []
    for _ in range(reps):
        sync(dev)
        t0 = time.perf_counter()
        a @ b
        sync(dev)                                      # stop the clock only after the work is done
        ts.append(time.perf_counter() - t0)
    return ts

MM = {}                                                # (device type, dtype name, size) -> list of seconds
def run_case(dev, dtype, size):
    t0 = time.time()
    ts = time_matmul(dev, size, dtype)
    MM[(dev.type, str(dtype).replace("torch.", ""), size)] = ts
    flops = 2 * size ** 3
    print(f"{dev.type:4s} {str(dtype).replace('torch.', ''):8s} {size:5d}: median {1000 * statistics.median(ts):9.3f} ms  "
          f"[min {1000 * min(ts):.3f}, max {1000 * max(ts):.3f}]  {flops / statistics.median(ts) / 1e9:9.1f} GFLOP/s   ({time.time() - t0:.1f} s)", flush=True)

for size in SIZES:
    run_case(CPU, torch.float32, size)
    if HAS_GPU:
        for dt in GPU_DTYPES:
            run_case(DEVICE, dt, size)
""")
n.code("""
print(f"{'size':>5} {'CPU fp32 ms':>12} {'GPU fp32 ms':>12} {'ratio':>8} {'worst-case ratio':>17}  {'spreads overlap?':>16}   {'GPU fp16 ms':>12} {'ratio vs CPU fp32':>18}")
MM_RATIO = {}
if not HAS_GPU:
    print("no GPU in this mode: nothing to compare (the CPU numbers above are all there is)")
for size in SIZES if HAS_GPU else []:
    c, g = MM[("cpu", "float32", size)], MM[(DEVICE.type, "float32", size)]
    ratio = statistics.median(c) / statistics.median(g)
    worst = min(c) / max(g)                            # fastest CPU rep over slowest GPU rep
    overlap = min(c) <= max(g) and min(g) <= max(c)
    MM_RATIO[size] = (ratio, overlap)
    h = MM[(DEVICE.type, "float16", size)]
    print(f"{size:>5} {1000 * statistics.median(c):>12.3f} {1000 * statistics.median(g):>12.3f} {ratio:>7.1f}x {worst:>16.1f}x  {str(overlap):>16}   "
          f"{1000 * statistics.median(h):>12.3f} {statistics.median(c) / statistics.median(h):>17.1f}x")
""")
n.md("""
## Part 2: one training epoch of the Chapter 5 MLP

The tiles are loaded as in Chapters 4 and 5 (same split, train-only statistics). The epoch includes the forward pass, the loss, the backward pass and the AdamW step for every batch; the batches already sit on the device, so we time the compute, not the disk.
""")
n.code(DATA)
n.code(SPLIT)
n.code("""
N_SUB = 256 if SMOKE else 2048
sub = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:N_SUB]]       # fixed random subset of the train tiles
EP_REPS = 2 if SMOKE else 3

def time_epoch(dev, idx, reps=EP_REPS):
    \"\"\"Median seconds for one training epoch over the tiles `idx` on `dev`, after one warm-up epoch.\"\"\"
    ld = TensorBatches(X_u8[idx], Y[idx], mean, std, 512, shuffle=True, device=dev, seed=0)
    secs = []
    for r in range(reps + 1):                          # run 0 is the warm-up (CUDA context, kernel selection)
        seed_everything(r)
        t = Trainer(MLP(hidden=(256,)), TrainConfig(epochs=1, opt="adamw", lr=1e-3, seed=r), device=dev)
        sync(dev)
        t0 = time.perf_counter()
        t.fit(ld)                                      # one epoch, no validation
        sync(dev)
        s = time.perf_counter() - t0
        print(f"  {dev.type} {len(idx):5d} tiles, run {r}{' (warm-up)' if r == 0 else ''}: {s:.3f} s", flush=True)
        if r > 0:
            secs.append(s)
    return secs

EP = {}
EP[("cpu", N_SUB)] = time_epoch(CPU, sub)
if HAS_GPU:
    EP[(DEVICE.type, N_SUB)] = time_epoch(DEVICE, sub)
    EP[(DEVICE.type, len(tr))] = time_epoch(DEVICE, tr)
""")
n.code("""
cpu_sub = statistics.median(EP[("cpu", N_SUB)])
cpu_per_tile = cpu_sub / N_SUB
print(f"CPU: {cpu_sub:.3f} s for {N_SUB} tiles = {1e6 * cpu_per_tile:.0f} us per tile  ->  scaled to {len(tr)} tiles: {cpu_per_tile * len(tr):.1f} s per epoch")
EPOCH_RATIO = None
if HAS_GPU:
    gpu_sub = statistics.median(EP[(DEVICE.type, N_SUB)])
    gpu_full = statistics.median(EP[(DEVICE.type, len(tr))])
    gpu_per_tile = gpu_full / len(tr)
    EPOCH_RATIO = cpu_per_tile / gpu_per_tile
    print(f"GPU: {gpu_sub:.3f} s for the same {N_SUB} tiles ({1e6 * gpu_sub / N_SUB:.0f} us per tile); "
          f"{gpu_full:.3f} s for the full {len(tr)}-tile epoch = {1e6 * gpu_per_tile:.0f} us per tile")
    print(f"ratio, per tile, CPU / GPU (full epoch): {EPOCH_RATIO:.1f}x   | same-subset ratio: {cpu_sub / gpu_sub:.1f}x")
    print(f"the GPU's own per-tile time changes with the amount of work: {1e6 * gpu_sub / N_SUB:.0f} us per tile on {N_SUB} tiles "
          f"vs {1e6 * gpu_per_tile:.0f} us on {len(tr)}: small jobs do not fill it")

print("\\nVERDICT")
if not HAS_GPU:
    print("  SMOKE mode on a machine without a CUDA GPU: only CPU timings ran, so there is no CPU-vs-GPU verdict. Run it on a T4.")
else:
    wins = [s for s in SIZES if MM_RATIO[s][0] > 1 and not MM_RATIO[s][1]]
    losses = [s for s in SIZES if MM_RATIO[s][0] < 1 and not MM_RATIO[s][1]]
    unclear = [s for s in SIZES if MM_RATIO[s][1]]
    big = max(SIZES)
    print(f"  matmul fp32: the GPU is clearly faster at sizes {wins or 'none'}, clearly slower at {losses or 'none'}, spreads overlap at {unclear or 'none'};"
          f" at {big} the median ratio is {MM_RATIO[big][0]:.1f}x, at {min(SIZES)} it is {MM_RATIO[min(SIZES)][0]:.2f}x.")
    h = statistics.median(MM[('cpu', 'float32', big)]) / statistics.median(MM[(DEVICE.type, 'float16', big)])
    print(f"  float16 on the GPU at {big}: {h:.1f}x faster than the CPU in float32.")
    print(f"  one MLP training epoch: {EPOCH_RATIO:.1f}x faster per tile on the GPU than on the CPU ({cpu_per_tile * len(tr):.1f} s vs {gpu_full:.2f} s for {len(tr)} tiles).")
    if losses or MM_RATIO[min(SIZES)][0] < MM_RATIO[big][0] / 3:
        print(f"  the advantage shrinks with size: at the smallest size the GPU spends its time on launching and waiting, not on arithmetic.")
""")
n.md("""
## What this means

"The GPU is 100 times faster" is not a fact about GPUs, it is a fact about a size. The table shows where the GPU starts to pay: a tiny multiplication is dominated by launching the kernel and by the `synchronize` we added to time it honestly, so small sizes favour the CPU or leave the two close. The gap opens as the matrices grow, and half precision (tensor cores on a T4) opens it further. The training-epoch ratio is the number that matters for this course, and it is usually smaller than the best matmul ratio, because a real step also launches many small kernels and pays Python overhead (check the verdict lines for your run).

Three rules fall out of it: always warm up and synchronize before timing, report the spread and not one run, and judge a device on the job you will actually run. The verdict lines printed above are generated from your run, so they are the ones to quote.
""")
n.save(Path(__file__).resolve().parents[1] / "experiments" / "e1_7.ipynb")
print("ok", len(n.cells), "cells")
