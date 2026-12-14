"""Source of repo/ch12/ch12.ipynb - Chapter 12: Engineering with PyTorch 2.x (epoch time, loader, AMP, compile, saving, export, devices, live profile). Build: py -3.12 repo/_src/ch12.py"""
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
            assert len(part.split("\n")) <= (16 if part.startswith("def pick_settings") else 15), "cell longer than 15 lines:\n" + part
            super().code(part)


n = Book()
n.md(r"""
# Chapter 12: Engineering with PyTorch 2.x: profile, then speed up

Every theory lesson of this chapter has one small example whose numbers you can check on paper. This notebook recomputes what a CPU can recompute, one section per lesson, and `assert`s that it matches what the lesson showed. Each section opens with a short theory cell (the idea, the formula, the hand calculation), then the code. Numbers that were *measured on a Colab T4* are copied into the notebook as literals (the notebook never reads the lesson folders or the experiment files); the asserts then check the arithmetic on top of them.

- 12.1 Where an epoch's time goes: five stages, the 47.6 % the GPU waits for data, 84 steps = 24.0 s.
- 12.2 DataLoader workers and `pin_memory`: the `max(L/w, C)` table, prefetch memory, the copy overlap.
- 12.3 Mixed precision: number ranges of fp32, fp16, bf16, fp16 underflow, the `GradScaler` by hand and for real.
- 12.4 `torch.compile`: kernels and memory traffic of a fused chain, graph breaks, recompiles, break-even.
- 12.5 Saving safely: checkpoint byte sizes, `weights_only=True`, an exact AdamW resume, atomic writes.
- 12.6 Export: the `torch.export` graph of `ConvNeXtMini` (node and op counts), dynamic batch, the `.pt2` file.
- 12.7 Device-agnostic code with `torch.accelerator`: one settings function, float32 sum order.
- 12.8 Live: profile a training loop on EuroSAT and apply the fixes one at a time.
- Experiment 12.9: the measured speed-up table (quoted at the end, run in `../experiments/e12_9.ipynb`).

**Device.** Sections 12.1 to 12.7 are arithmetic and tiny models and take seconds on any machine. Section 12.8 is the live one: on a Colab T4 it profiles `ConvNeXtMini` at batch 256 on the real JPEG loader. On a CPU it falls back to batch 64 and a handful of steps, runs only what means something there, and prints `GPU only, skipped on CPU` for the rest (fp16 AMP, `pin_memory`, `channels_last`, `torch.compile`) instead of inventing numbers. The CPU run takes a few minutes. The last cell prints the runtime.
""")
n.code("""
import sys, os, math, time, io, copy, zipfile, tempfile, inspect, collections, contextlib, re
from pathlib import Path
ON_COLAB = "google.colab" in sys.modules
TW = Path("..") / "torchwheel_dev"                        # the course package, one folder up
if not TW.exists():                                        # Colab starts in /content
    TW = Path("/content/repo/torchwheel_dev")
if not TW.exists():                                        # the unpacked course package
    TW = Path("/content/tw")
sys.path.insert(0, str(TW.resolve()))
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
""")
n.code("""
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
T_NB = time.time()
GPU = torch.cuda.is_available()
DEVICE = torch.device("cuda" if GPU else "cpu")
print("device:", DEVICE, "|", torch.cuda.get_device_name(0) if GPU else "no CUDA GPU: small CPU run")
GPU_ONLY = "GPU only, skipped on CPU"
""")

# ---- 12.1 ----------------------------------------------------------------------------
n.md(r"""
## 12.1 Where an epoch's time goes

One training step is five stages in a row: wait for the batch, copy it to the device, forward, backward, optimizer step. One epoch is the number of steps times the step time:

$$T_{\text{epoch}} = \underbrace{\lfloor N_{\text{train}} / B \rfloor}_{\text{steps}} \cdot (t_{\text{load}} + t_{\text{copy}} + t_{\text{fwd}} + t_{\text{bwd}} + t_{\text{opt}})$$

With $N_{\text{train}} = 21{,}600$ tiles and $B = 256$ there are $\lfloor 84.375 \rfloor = 84$ steps (`drop_last=True` drops $96$ tiles). Lesson 12.1 measured the stages on a T4 with `num_workers=0`: the mean step is $285.679$ ms and the loader alone is $136.0$ ms of it, so the GPU waits $136.0 / 285.679 = 47.6\%$ of the step. Hand check: $84 \cdot 285.679 / 1000 = 24.0$ s per epoch.
""")
n.code("""
STAGE_MS = {"load": 136.0, "copy": 4.2, "forward": 32.1, "backward": 111.6, "optimizer": 1.8}
STEP_MS = 285.679                                          # mean step, the five stage means add up to it
share = {k: round(100 * v / STEP_MS, 1) for k, v in STAGE_MS.items()}
print("stage share of the step (%):", share)
assert round(sum(STAGE_MS.values()), 1) == 285.7
# lesson 12.1 shows 47.6 / 1.5 / 11.2 / 39.1 / 0.6 %
assert share == {"load": 47.6, "copy": 1.5, "forward": 11.2, "backward": 39.1, "optimizer": 0.6}
compute = sum(v for k, v in STAGE_MS.items() if k not in ("load", "copy"))
print("compute", round(compute, 1), "ms | GPU waits for data + copy:",
      round(100 * (STAGE_MS["load"] + STAGE_MS["copy"]) / STEP_MS, 1), "%")
assert round(compute, 1) == 145.5                          # lesson 12.1 shows 145.5 ms of compute
assert round(100 * (STAGE_MS["load"] + STAGE_MS["copy"]) / STEP_MS, 1) == 49.1   # lesson 12.1 shows 49.1 %
""")
n.code("""
TRAIN, B = 21_600, 256
steps = TRAIN // B
print("steps", steps, "| dropped", TRAIN - steps * B, "| epoch", round(steps * STEP_MS / 1000, 1), "s")
assert (steps, TRAIN - steps * B, steps * B) == (84, 96, 21_504)    # lesson 12.1 shows 84 steps, 96 dropped
assert round(steps * STEP_MS / 1000, 1) == 24.0                      # lesson 12.1 shows 24.0 s per epoch
assert round(steps * STAGE_MS["load"] / 1000, 1) == 11.4 and round(steps * compute / 1000, 1) == 12.2
assert int(round(B / (STEP_MS / 1000))) == 896                       # lesson 12.1 shows 896 images per second
f32, u8 = B * 3 * 64 * 64 * 4, B * 3 * 64 * 64
print("one batch:", f"{f32:,}", "bytes as float32,", f"{u8:,}", "as uint8")
assert (f32, u8) == (12_582_912, 3_145_728)                          # lesson 12.1 shows 12,582,912 and 3,145,728
print("made-up bars, load 25 + compute 5: GPU idle", round(100 * 25 / 30, 1), "%")
assert round(100 * 25 / 30, 1) == 83.3 and round(100 * 5 / 30, 1) == 16.7
""")

# ---- 12.2 ----------------------------------------------------------------------------
n.md(r"""
## 12.2 DataLoader workers and `pin_memory`

With $w$ workers, each loading one batch in time $L$, a new batch is ready every $L/w$. The GPU needs $C$ per batch, so the period of the pipeline and the idle fraction are

$$\text{period}(w) = \max(L/w,\; C), \qquad \text{idle}(w) = \frac{\text{period} - C}{\text{period}}, \qquad w_{\text{needed}} = \lceil L / C \rceil .$$

Made-up units $L = 30$, $C = 6$: with $w = 0$ nothing overlaps, the period is $L + C = 36$ and idle is $30/36 = 83.3\%$. With $w = 2$: $\max(15, 6) = 15$, idle $= 9/15 = 60\%$. Five workers are enough: $\lceil 30/6 \rceil = 5$. Each worker keeps `prefetch_factor=2` batches in flight, so $w$ workers hold $2w$ batches ($12$ MiB each at batch 256, float32).
""")
n.code("""
L, C = 30, 6                                               # made-up unit times
rows = []
for w in range(6):
    period = L + C if w == 0 else max(L / w, C)
    rows.append((w, period, round(100 * (period - C) / period, 1)))
    print(f"workers {w}: period {period:5.1f}  idle {rows[-1][2]:5.1f} %")
# lesson 12.2 shows idle 83.3, 80.0, 60.0, 40.0, 20.0, 0.0 % and period 36, 30, 15, 10, 7.5, 6
assert [r[2] for r in rows] == [83.3, 80.0, 60.0, 40.0, 20.0, 0.0]
assert [r[1] for r in rows] == [36, 30, 15, 10, 7.5, 6] and math.ceil(L / C) == 5
""")
n.code("""
dl0 = torch.utils.data.DataLoader(range(8), batch_size=2, num_workers=0)
dl2 = torch.utils.data.DataLoader(range(8), batch_size=2, num_workers=2)   # no worker starts yet
print("defaults: prefetch_factor", dl2.prefetch_factor, "| persistent_workers", dl2.persistent_workers,
      "| pin_memory", dl2.pin_memory)
assert dl0.prefetch_factor is None and dl2.prefetch_factor == 2        # lesson 12.2 shows prefetch 2
assert dl2.persistent_workers is False and dl2.pin_memory is False
try:
    torch.utils.data.DataLoader(range(8), num_workers=0, prefetch_factor=2)
except ValueError as e:
    print("prefetch_factor without workers:", type(e).__name__)
mib = lambda w: w * 2 * (B * 3 * 64 * 64 * 4) / 2**20
print("in flight:", {w: (2 * w, mib(w)) for w in (1, 2, 4)})
assert (mib(1), mib(2), mib(4)) == (24.0, 48.0, 96.0)              # lesson 12.2 shows 48 MiB for 2 workers
""")
n.code("""
copy_t, comp_t = 4, 6                                      # made up: copy 4, compute 6
serial, overlap = copy_t + comp_t, max(copy_t, comp_t)
print("copy then compute:", serial, "| copy overlapped:", overlap, "| saved", 100 * (serial - overlap) // serial, "%")
assert (serial, overlap, 100 * (serial - overlap) // serial) == (10, 6, 40)    # lesson 12.2 shows 10 -> 6, 40 %
# T4 step means (ms), lesson 12.2: batch 256, 30 steps, 2 vCPUs, workers 0 / 2 / 2 + pin / 4
STEP = {"w0": 294.029, "w2": 168.39, "w2pin": 166.52, "w4": 179.089}
sp = {k: round(STEP["w0"] / v, 2) for k, v in STEP.items()}
print("T4 speed-up vs 0 workers:", sp)
assert (sp["w2"], sp["w2pin"], sp["w4"]) == (1.75, 1.77, 1.64)      # lesson 12.2 shows 1.75, 1.77, 1.64
print("4 workers on 2 vCPUs are slower than 2:", STEP["w4"] > STEP["w2"])
""")

# ---- 12.3 ----------------------------------------------------------------------------
n.md(r"""
## 12.3 Mixed precision: number ranges, underflow, the `GradScaler`

A float with $e$ exponent bits and $m$ mantissa bits has machine epsilon $2^{-m}$ and a smallest normal number $2^{2-2^{e-1}}$. fp16 has $e=5$, $m=10$: max $65{,}504$, smallest normal $2^{-14} \approx 6.1\cdot10^{-5}$, subnormals down to $2^{-24}$. bf16 has $e=8$, $m=7$ (the range of fp32, but a coarse grid). A gradient of $10^{-8}$ is below half of $2^{-24}$ and becomes $0$ in fp16. The fix is to scale the loss by $S$ before the backward pass and divide the gradients by $S$ before the step:

$$g_{\text{fp16}} = \text{fp16}(S \cdot g), \qquad g = g_{\text{fp16}} / S .$$

Hand check with $S = 2^{16} = 65536$: $10^{-8} \cdot 65536 = 6.55\cdot10^{-4} > 6.1\cdot10^{-5}$, so it survives. If $S \cdot g$ overflows ($> 65{,}504$) the step is skipped and $S$ is halved.
""")
n.code("""
FMT = {}
for name, dt in [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)]:
    fi = torch.finfo(dt)
    FMT[name] = (fi.bits, round(-math.log2(fi.eps)), float(fi.max), float(fi.smallest_normal))
    print(name, "bits", fi.bits, "mantissa", FMT[name][1], "max", f"{fi.max:.4g}", "tiny", f"{fi.smallest_normal:.3g}")
assert FMT["fp16"][:3] == (16, 10, 65504.0) and FMT["fp16"][3] == 2.0**-14      # lesson 12.3 shows 65,504
assert FMT["bf16"][:2] == (16, 7) and FMT["fp32"][:2] == (32, 23)
assert FMT["bf16"][3] == FMT["fp32"][3] == 2.0**-126
SUB = 2.0**-24                                             # smallest fp16 number (subnormal)
""")
n.code("""
g = torch.tensor(1e-8)
print("1e-8 ->  fp16", g.half().item(), "| bf16", g.bfloat16().item())
assert g.half().item() == 0.0 and g.bfloat16().item() > 0 and 1e-8 < SUB / 2     # underflow in fp16 only
big = torch.tensor(70000.0)
print("70000 -> fp16", big.half().item(), "| bf16", big.bfloat16().item())
assert math.isinf(big.half().item()) and big.bfloat16().item() == 70144.0       # lesson 12.3 shows 70,144
assert 70000 / 512 == 136.71875 and 137 * 512 == 70144                           # bf16 grid at 70,000 is 512
one = {k: (torch.tensor(1.0, dtype=d) + torch.tensor(1e-4, dtype=d)).item() for k, d in
       [("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)]}
print("1 + 1e-4 =", one)
assert one["fp16"] == 1.0 and one["bf16"] == 1.0 and one["fp32"] > 1.0
""")
n.code("""
S = 2.0**16
scaled = 1e-8 * S
back = torch.tensor(scaled).half().float().item() / S
print(f"scale: 1e-8 * 65536 = {scaled:.4e} (fp16 tiny is 6.1e-05) -> back {back:.4e}")
assert scaled > FMT["fp16"][3] * 10 and abs(back / 1e-8 - 1) < 0.001
rows, s = [], S
while True:                                                # a true gradient 2.0: S halves until it fits
    h = torch.tensor(2.0 * s).half().item()
    rows.append((int(s), h))
    if math.isfinite(h):
        break
    s *= 0.5
print("S, 2.0 * S in fp16:", rows)
assert [r[0] for r in rows] == [65536, 32768, 16384] and rows[-1][1] / rows[-1][0] == 2.0
""")
n.code("""
sc, p = torch.amp.GradScaler("cpu"), torch.nn.Parameter(torch.ones(2))
opt = torch.optim.SGD([p], lr=0.1)
def one_step(c):
    opt.zero_grad()
    sc.scale((p * torch.tensor([c, 1.0])).sum()).backward()
    sc.step(opt); sc.update()
one_step(1e36)                                             # S * 1e36 overflows float32: step skipped
print("after an overflow: scale", sc.get_scale(), "| weights", p.data.tolist())
assert sc.get_scale() == 32768.0 and torch.equal(p.data, torch.ones(2))
one_step(1.0)                                              # a clean step: unscaled before the update
assert torch.allclose(p.data, torch.tensor([0.9, 0.9]))
for _ in range(1999):
    one_step(1.0)                                          # 2000 clean steps since the skip: S doubles
print("after 2000 clean steps: scale", sc.get_scale())
assert sc.get_scale() == 65536.0                           # lesson 12.3 shows halve on overflow, double after 2000
""")
n.code("""
tiny = torchvision.models.convnext_tiny(weights=None, num_classes=10)
NP = sum(q.numel() for q in tiny.parameters())
print("convnext_tiny:", f"{NP:,}", "parameters | fp32 weights", round(NP * 4 / 1e6, 1), "MB | weights + grads + AdamW",
      round(NP * 16 / 1e6, 1), "MB")
assert NP == 27_827_818 and round(NP * 4 / 1e6, 1) == 111.3 and round(NP * 16 / 1e6, 1) == 445.2
# T4 literals of lesson 12.3: median step ms and peak MiB, fp32 vs autocast fp16
T4 = {"mini": (171.324, 64.092, 1981.7, 1380.3), "tiny": (1248.374, 332.326, 7609.2, 4707.1)}
r = {k: (round(v[0] / v[1], 2), round(v[2] / v[3], 2)) for k, v in T4.items()}
print("T4 speed-up and memory ratio:", r, "| T4 has native bf16:", False)
assert r == {"mini": (2.67, 1.44), "tiny": (3.76, 1.62)}   # lesson 12.3 shows 2.67x / 3.76x and 1.44 / 1.62
""")

# ---- 12.4 ----------------------------------------------------------------------------
n.md(r"""
## 12.4 `torch.compile`: what a graph compiler buys you

A chain such as $y = \text{gelu}(x \cdot w + b)$ runs in eager mode as three kernels, and each kernel reads its input from memory and writes its output back. Fused into one kernel it reads $x$ once and writes $y$ once. For a tensor of $n$ bytes: eager traffic $= 6n$, fused $= 2n$, a factor $3$. Hand check on four numbers, $w = 2$, $b = 0.5$, $x = (-1, 0, 0.5, 1)$: $xw = (-2, 0, 1, 2)$, $+b = (-1.5, 0.5, 1.5, 2.5)$, $\text{gelu}(t) = t\,\Phi(t)$ gives $(-0.1, 0.346, 1.4, 2.484)$.

Compiling costs time once. If a step saves $\Delta$ ms and the first (compiling) step costs $T_c$ seconds, the break-even is $\lceil T_c / \Delta \rceil$ steps.
""")
n.code("""
x = torch.tensor([-1.0, 0.0, 0.5, 1.0])
t1 = x * 2.0
t2 = t1 + 0.5
y = F.gelu(t2)
print("x*w", t1.tolist(), "| +b", t2.tolist(), "| gelu", [round(v, 3) for v in y.tolist()])
assert t1.tolist() == [-2.0, 0.0, 1.0, 2.0] and t2.tolist() == [-1.5, 0.5, 1.5, 2.5]
assert [round(v, 3) for v in y.tolist()] == [-0.1, 0.346, 1.4, 2.484]       # lesson 12.4 shows these four
assert abs(1.5 * 0.5 * (1 + math.erf(1.5 / math.sqrt(2))) - y[2].item()) < 1e-6
print("small tensor: eager", 6 * 16, "bytes, fused", 2 * 16)
assert (6 * 16, 2 * 16) == (96, 32)
""")
n.code("""
shape = (256, 128, 16, 16)
numel = math.prod(shape)
nbytes = numel * 4
eager, fused = 6 * nbytes, 2 * nbytes
print(f"{numel:,} elements, {nbytes // 2**20} MiB per tensor")
print(f"traffic: eager {eager // 2**20} MiB, fused {fused // 2**20} MiB")
assert numel == 8_388_608 and nbytes == 33_554_432                       # lesson 12.4 shows 32 MiB per tensor
assert (eager, fused) == (201_326_592, 67_108_864) and eager // fused == 3   # 192 MiB vs 64 MiB, a factor 3
""")
n.code("""
import logging
import torch._dynamo as dyn
torch._logging.set_logs(dynamo=logging.ERROR)              # quiet the graph-break notices
class Itemy(nn.Module):
    def forward(self, x):
        y = x * 2.0
        if y.sum().item() > 0:                             # needs the value: the graph breaks here
            y = y + 1
        return F.gelu(y)
dyn.reset()
ex = dyn.explain(Itemy())(torch.ones(4))
print("graphs", ex.graph_count, "| graph breaks", ex.graph_break_count)
assert (ex.graph_count, ex.graph_break_count) == (2, 1)    # lesson 12.4 shows 2 graphs, 1 break
""")
n.code("""
class Chain(nn.Module):
    def forward(self, x):
        return F.gelu(x * 2.0 + 0.5)
dyn.reset()
xx = torch.randn(4)
ex = dyn.explain(Chain())(xx)
print("clean chain: graphs", ex.graph_count, "| breaks", ex.graph_break_count)
assert (ex.graph_count, ex.graph_break_count) == (1, 0)
whole = torch.compile(Chain(), backend="eager", fullgraph=True)       # fullgraph=True refuses any break
assert torch.allclose(whole(xx), Chain()(xx))
""")
n.code("""
dyn.reset()
calls = []
def counting(gm, example_inputs):                          # a tiny backend: counts how often dynamo compiles
    calls.append(1)
    return gm.forward
f = torch.compile(lambda t: F.gelu(t * 2.0 + 0.5), backend=counting)
seen = []
for k in (4, 8, 16, 4):
    f(torch.randn(k))
    seen.append(len(calls))
print("lengths 4, 8, 16, 4 -> compiles so far:", seen)
assert seen == [1, 2, 2, 2]            # lesson 12.4 shows a recompile for the new length, then dynamic shapes
""")
n.code("""
EAGER_MS, COMPILED_MS, FIRST_S = 167.492, 108.98, 57.86    # lesson 12.4, ConvNeXtMini b256 on the T4 (medians)
saved = EAGER_MS - COMPILED_MS
be = FIRST_S / (saved / 1000)
print(f"saved {saved:.1f} ms per step | break-even {math.ceil(be)} steps")
print(f"= {be / 84:.1f} epochs of 84 steps")
assert round(EAGER_MS / COMPILED_MS, 2) == 1.54                          # lesson 12.4 shows 1.54x
assert (round(saved, 1), math.ceil(be), round(be / 84, 1)) == (58.5, 989, 11.8)
assert round(84 * saved / 1000, 1) == 4.9                                # 4.9 s saved per epoch
""")

# ---- 12.5 ----------------------------------------------------------------------------
n.md(r"""
## 12.5 Saving safely: `state_dict`, `weights_only=True`, resume

A checkpoint with only the weights is $4P$ bytes for $P$ float32 parameters. With AdamW it also stores two moments per parameter, $m$ and $v$, so a full checkpoint is about $3 \cdot 4P = 12P$ bytes, three times bigger. `ConvNeXtMini` has $P = 412{,}970$: $4P = 1{,}651{,}880$ bytes, plus a few KB of zip overhead.

AdamW bias-corrects its moments, $\hat m_t = m_t/(1-\beta_1^t)$, $\hat v_t = v_t/(1-\beta_2^t)$, and updates $w \leftarrow w - \eta\,\hat m_t/(\sqrt{\hat v_t}+\epsilon)$. Hand check, $\eta = 0.1$, gradients $1, 1, -1$: $m_2 = 0.19$, and at $t=3$: $m_3 = 0.9\cdot0.19 - 0.1 = 0.071$, $\hat m_3 = 0.071/(1-0.9^3) = 0.262$, update $0.0262$. A resume that forgets the optimizer state restarts at $t=1$ and takes a full step of $0.1$ in the wrong direction.
""")
n.code("""
from torchwheel.models import ConvNeXtMini
m = ConvNeXtMini()
torch.manual_seed(0)
opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
xb, yb = torch.randn(16, 3, 64, 64), torch.randint(0, 10, (16,))
for _ in range(2):
    opt.zero_grad()
    F.cross_entropy(m(xb), yb).backward()
    opt.step()
P = sum(q.numel() for q in m.parameters())
print("parameters", f"{P:,}", "| tensors in the state_dict", len(m.state_dict()))
assert P == 412_970 and len(m.state_dict()) == 64 and 4 * P == 1_651_880
""")
n.code("""
b1, b2 = io.BytesIO(), io.BytesIO()
torch.save(m.state_dict(), b1)
torch.save({"model": m.state_dict(), "optimizer": opt.state_dict(), "step": 2}, b2)
s1, s2 = len(b1.getvalue()), len(b2.getvalue())
print(f"weights only {s1:,} bytes | with AdamW {s2:,} bytes | ratio {s2 / s1:.3f}")
# lesson 12.5 shows 1,673,613 and 5,032,355 bytes (T4 files, torch 2.14); other versions: < 1 %
assert abs(s1 - 1_673_613) / 1_673_613 < 0.01 and abs(s2 - 5_032_355) / 5_032_355 < 0.01
assert round(5_032_355 / 1_673_613, 3) == 3.007                                  # lesson 12.5 shows 3.007
z = zipfile.ZipFile(io.BytesIO(b2.getvalue()))
data = [i for i in z.infolist() if "/data/" in i.filename]
print("zip entries with data:", len(data), "| stored, not compressed:", all(i.compress_type == 0 for i in data))
assert len(data) == 256 and sum(i.file_size for i in data) == 3 * 1_651_880 + 256
""")
n.code("""
b_1, b_2, lr, eps = 0.9, 0.999, 0.1, 1e-8
m_, v_, ups = 0.0, 0.0, []
for t, g in enumerate([1.0, 1.0, -1.0], start=1):
    m_, v_ = b_1 * m_ + (1 - b_1) * g, b_2 * v_ + (1 - b_2) * g * g
    ups.append(lr * (m_ / (1 - b_1**t)) / ((v_ / (1 - b_2**t)) ** 0.5 + eps))
    print(f"t={t} m={m_:.4f} m_hat={m_ / (1 - b_1**t):.4f} update {ups[-1]:.4f}")
assert round(ups[2], 4) == 0.0262 and round(1.0 - ups[0] - ups[1], 3) == 0.8       # lesson 12.5 shows 0.0262, w 0.8
w = torch.nn.Parameter(torch.tensor([1.0]))
op = torch.optim.AdamW([w], lr=lr, weight_decay=0.0)
for g in (1.0, 1.0):
    w.grad = torch.tensor([g])
    op.step()
state, w_keep, w_fresh = op.state_dict(), w.detach().clone(), w.detach().clone()
""")
n.code("""
wk, wf = torch.nn.Parameter(w_keep), torch.nn.Parameter(w_fresh)
ok, of = torch.optim.AdamW([wk], lr=lr, weight_decay=0.0), torch.optim.AdamW([wf], lr=lr, weight_decay=0.0)
ok.load_state_dict(state)                                  # the resume keeps m, v and the step count
for q, o_ in ((wk, ok), (wf, of)):
    q.grad = torch.tensor([-1.0])
    o_.step()
print("third step with the saved state:", round(wk.item(), 4), "| with a fresh optimizer:", round(wf.item(), 4))
assert round(wk.item(), 4) == 0.7738 and round(wf.item(), 4) == 0.9      # lesson 12.5 shows 0.7738 vs 0.9
""")
n.code("""
class Cfg:                                                 # a plain Python object inside a checkpoint
    def __init__(self):
        self.lr = 0.1
tmp = Path(tempfile.mkdtemp())
torch.save({"w": torch.ones(2), "cfg": Cfg()}, tmp / "cfg.pt")
torch.save({"w": torch.ones(2)}, tmp / "ok.pt")
assert torch.equal(torch.load(tmp / "ok.pt")["w"], torch.ones(2))            # tensors only: loads in safe mode
try:
    torch.load(tmp / "cfg.pt")
except Exception as e:
    msg = re.sub(r"\\x1b\\[[0-9;]*m", "", str(e))
    print(type(e).__name__, "|", msg.strip().splitlines()[0][:80])
    assert type(e).__name__ == "UnpicklingError" and "Cfg" in msg and "weights_only" in msg
print("weights_only=False loads it:", type(torch.load(tmp / "cfg.pt", weights_only=False)["cfg"]).__name__)
""")
n.code("""
def build():
    torch.manual_seed(1)
    net = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Dropout(0.5), nn.Linear(16, 3))
    o = torch.optim.AdamW(net.parameters(), lr=0.05)
    return net, o, torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=10)
gx = torch.Generator().manual_seed(0)
X = torch.randn(64, 8, generator=gx)                       # made-up data: 64 points, 8 features, 3 classes
Y = ((X[:, 0] + 0.5 * X[:, 1] > 0).long() + (X[:, 2] > 0.5).long()).clamp(max=2)
def epoch(net, o, sch):
    net.train()
    perm, tot = torch.randperm(64), 0.0                    # shuffling uses the global CPU RNG
    for i in range(0, 64, 16):
        idx = perm[i:i + 16]
        o.zero_grad(); loss = F.cross_entropy(net(X[idx]), Y[idx]); loss.backward(); o.step()
        tot += loss.item() * 16
    sch.step()
    return tot / 64
""")
n.code("""
torch.manual_seed(42)
net, o, sch = build()
for _ in range(4):
    epoch(net, o, sch)
buf = io.BytesIO()
torch.save({"model": net.state_dict(), "optimizer": o.state_dict(), "scheduler": sch.state_dict(),
            "rng": torch.get_rng_state()}, buf)
buf.seek(0)
CK = torch.load(buf, weights_only=True)                    # tensors, numbers, strings only: safe mode works
path_a = [epoch(net, o, sch) for _ in range(2)]            # path A: never stopped
def resume(rng=True):
    ck = copy.deepcopy(CK)
    n2, o2, s2 = build()
    n2.load_state_dict(ck["model"]); o2.load_state_dict(ck["optimizer"]); s2.load_state_dict(ck["scheduler"])
    torch.manual_seed(999)
    if rng:
        torch.set_rng_state(ck["rng"])
    return [epoch(n2, o2, s2) for _ in range(2)]
""")
n.code("""
path_c, path_b = resume(), resume(rng=False)
print("A never stopped :", [round(v, 4) for v in path_a])
print("C full resume   :", [round(v, 4) for v in path_c])
print("B without RNG   :", [round(v, 4) for v in path_b])
assert path_a == path_c                                    # lesson 12.5: a full resume is bitwise identical
assert path_b != path_a
assert [round(v, 4) for v in path_a] == [0.6128, 0.7495]   # lesson 12.5 shows 0.6128 and 0.7495
""")
n.code("""
latest = tmp / "latest.pt"
torch.save({"epoch": 1, "w": torch.ones(1000)}, latest)
nb = io.BytesIO()
torch.save({"epoch": 2, "w": torch.ones(1000)}, nb)
data = nb.getvalue()
with open(tmp / "latest.pt.tmp", "wb") as fh:
    fh.write(data[: len(data) // 2])                       # a crash while writing the temp file
print("after a crash on the temp file, latest.pt is epoch", torch.load(latest)["epoch"])
assert torch.load(latest)["epoch"] == 1
with open(tmp / "latest.pt.tmp", "wb") as fh:
    fh.write(data); fh.flush(); os.fsync(fh.fileno())
os.replace(tmp / "latest.pt.tmp", latest)                  # atomic: the name flips in one step
print("after os.replace, latest.pt is epoch", torch.load(latest)["epoch"])
assert torch.load(latest)["epoch"] == 2
""")

# ---- 12.6 ----------------------------------------------------------------------------
n.md(r"""
## 12.6 Export: `torch.export`

`torch.export.export(model, example_inputs)` traces the tensor computation ahead of time into a graph of ATen operators (`ExportedProgram`). The graph has one `placeholder` per parameter and per input, one `call_function` per operator and one `output`. For `ConvNeXtMini` ($64$ parameter tensors, one input): $64 + 1 = 65$ placeholders, $63$ operators, $1$ output, so $65 + 63 + 1 = 129$ nodes. The $63$ operators are $18 + 13 + 10 + 9 + 6 + 6 + 1$ (`permute`, `linear`, `layer_norm`, `conv2d`, `gelu`, `add`, `mean`). A data-dependent `if x.sum().item() > 0` cannot be exported, because the graph has no value to branch on. A `print` runs once at export time and is gone from the graph.
""")
n.code("""
m = ConvNeXtMini().eval()
x1 = torch.randn(1, 3, 64, 64)
ep = torch.export.export(m, (x1,))
nodes = list(ep.graph.nodes)
kinds = collections.Counter(nd.op for nd in nodes)
print("nodes", len(nodes), dict(kinds))
assert (len(nodes), kinds["placeholder"], kinds["call_function"], kinds["output"]) == (129, 65, 63, 1)
ops = collections.Counter(str(nd.target).replace("aten.", "").split(".")[0] for nd in nodes
                          if nd.op == "call_function")
print(dict(ops))
# lesson 12.6 shows permute 18, linear 13, layer_norm 10, conv2d 9, gelu 6, add 6, mean 1
assert dict(ops) == {"permute": 18, "linear": 13, "layer_norm": 10, "conv2d": 9, "gelu": 6, "add": 6, "mean": 1}
with torch.no_grad():
    assert (ep.module()(x1) - m(x1)).abs().max().item() == 0.0
""")
n.code("""
class Itemy2(nn.Module):
    def forward(self, x):
        return x + 1 if x.sum().item() > 0 else x - 1
class Printy(nn.Module):
    def forward(self, x):
        print("hi")
        return F.gelu(x * 2.0 + 0.5)
def try_export(M, xs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        try:
            return torch.export.export(M(), (xs,)), None, out.getvalue()
        except Exception as e:
            return None, type(e).__name__, out.getvalue()
_, err, _ = try_export(Itemy2, torch.randn(4))
print("if x.sum().item() > 0 ->", err)
assert err == "GuardOnDataDependentSymNode"                # lesson 12.6 shows this error name
""")
n.code("""
ep_p, err_p, printed = try_export(Printy, torch.randn(4))
with contextlib.redirect_stdout(io.StringIO()) as run_out:
    ep_p.module()(torch.randn(4))
print("print() ran", printed.count("hi"), "time at export and", run_out.getvalue().count("hi"), "times at run")
assert err_p is None and printed == "hi\\n" and run_out.getvalue() == ""
b = torch.export.Dim("batch", min=1, max=64)
epd = torch.export.export(m, (torch.randn(2, 3, 64, 64),), dynamic_shapes={"x": {0: b}})
with torch.no_grad():
    d7 = (epd.module()(torch.randn(7, 3, 64, 64)).shape, (epd.module()(x1) - m(x1)).abs().max().item())
print("dynamic batch 1..64: batch 7 gives", tuple(d7[0]), "| diff at batch 1:", d7[1])
assert tuple(d7[0]) == (7, 10) and d7[1] == 0.0
""")
n.code("""
def guard(fn):
    try:
        fn()
    except AssertionError as e:
        return str(e).split("\\n")[0].strip()
g_static = guard(lambda: ep.module()(torch.randn(7, 3, 64, 64)))
g_dyn = guard(lambda: epd.module()(torch.randn(100, 3, 64, 64)))
print("static batch 7  ->", g_static, "\\ndynamic batch 100 ->", g_dyn)
assert g_static == "Guard failed: x.size()[0] == 1" and g_dyn == "Guard failed: x.size()[0] <= 64"
torch.export.save(epd, tmp / "dyn.pt2")
torch.export.save(ep, tmp / "static.pt2")
sizes = ((tmp / "dyn.pt2").stat().st_size, (tmp / "static.pt2").stat().st_size)
print("file sizes (bytes): dynamic", f"{sizes[0]:,}", "| static", f"{sizes[1]:,}", "| 4P =", f"{4 * 412_970:,}")
# lesson 12.6 shows .pt2 of 1,911,144 (dynamic) and 1,856,963 (static) bytes
assert abs(sizes[0] - 1_911_144) / 1_911_144 < 0.01 and abs(sizes[1] - 1_856_963) / 1_856_963 < 0.01
""")

# ---- 12.7 ----------------------------------------------------------------------------
n.md(r"""
## 12.7 Device-agnostic code with `torch.accelerator`

Write one function that looks at the machine and returns every setting that depends on it, and use only that function. `torch.accelerator.is_available()` and `current_accelerator()` work for CUDA, Apple MPS and others, and return "no accelerator" on a CPU. The rules: AMP only on CUDA, bf16 if the card supports it natively (then no `GradScaler`), fp16 plus `GradScaler` otherwise (a T4), `pin_memory` and workers only with CUDA, `torch.compile` only with CUDA, `map_location` always the device you are on.

Summing floats is not associative: in float32 near $10^8$ the grid is $8$ apart, so $(10^8 + 1) - 10^8 + 1 = 1$ left to right but $(10^8 - 10^8) + (1 + 1) = 2$ pairwise. That is one reason a CPU and a GPU never agree to the last digit.
""")
n.code("""
def pick_settings():
    if torch.accelerator.is_available():
        kind = torch.accelerator.current_accelerator().type
    else:
        kind = "cpu"
    cuda = kind == "cuda"
    bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    return dict(
        device=kind,
        amp_dtype="bf16" if bf16 else "fp16" if cuda else "off",
        grad_scaler=cuda and not bf16,
        pin_memory=cuda,
        num_workers=min(2, os.cpu_count()) if cuda else 0,
        compile=cuda,
        map_location=kind,
    )
""")
n.code("""
def settings_for(kind, bf16_ok, cores):                    # the same rule with the machine passed in
    cuda = kind == "cuda"
    return dict(device=kind, amp_dtype="bf16" if cuda and bf16_ok else "fp16" if cuda else "off",
                grad_scaler=bool(cuda and not bf16_ok), pin_memory=cuda,
                num_workers=min(2, cores) if cuda else 0, compile=cuda, map_location=kind)
here = pick_settings()
for k, v in here.items():
    print(f"{k!r}: {v!r}")
kind = here["device"]
bf16_native = GPU and torch.cuda.is_bf16_supported(including_emulation=False)
assert here == settings_for(kind, bf16_native, os.cpu_count())
assert len(here) == 7                                      # lesson 12.7 shows seven keys
""")
n.code("""
t4, mac = settings_for("cuda", False, 2), settings_for("mps", False, 8)
newer = settings_for("cuda", True, 8)
print("T4    :", t4)
print("newer :", newer["amp_dtype"], "grad_scaler", newer["grad_scaler"])
assert t4["amp_dtype"] == "fp16" and t4["grad_scaler"] and t4["num_workers"] == 2    # lesson 12.7 shows the T4 column
assert mac["amp_dtype"] == "off" and mac["num_workers"] == 0 and not mac["compile"]
assert newer["amp_dtype"] == "bf16" and newer["grad_scaler"] is False
if not GPU:
    assert not torch.accelerator.is_available() and torch.accelerator.current_accelerator() is None
dt = {d: str(torch.get_autocast_dtype(d)).replace("torch.", "") for d in ("cuda", "cpu", "mps")}
print("default autocast dtype:", dt)
assert dt == {"cuda": "float16", "cpu": "bfloat16", "mps": "float16"}
""")
n.code("""
v = torch.tensor([1e8, 1.0, -1e8, 1.0])
left, acc = [], torch.tensor(0.0)
for a in v:                                                # left to right, one float32 add at a time
    acc = acc + a
    left.append(acc.item())
pair = (v[0] + v[2]) + (v[1] + v[3])
print("float32 left to right:", left, "| pairwise:", pair.item(), "| float64:", v.double().cumsum(0)[-1].item())
assert left == [1e8, 1e8, 0.0, 1.0] and pair.item() == 2.0       # lesson 12.7 shows 1 vs 2
assert v.double().cumsum(0)[-1].item() == 2.0
# a made-up .item() every step: 84 steps, launch 1 ms, GPU work 12 ms (lesson 12.1's numbers)
free, each = 84 * 12 + 1, 84 * (1 + 12)
print("free-running", free, "ms | .item() every step", each, "ms | lost", each - free, "ms =", round(100 * (each - free) / free, 1), "%")
assert (free, each, each - free, round(100 * (each - free) / free, 1)) == (1009, 1092, 83, 8.2)   # lesson 12.7
""")

# ---- 12.8 ----------------------------------------------------------------------------
n.md(r"""
## 12.8 Live: profile, then speed up

The method of the whole chapter in one loop. **Measure first**: run `torch.profiler` on a few training steps, read the table, and see whether the step is waiting for data (the loader) or computing. **Then change one thing at a time**, time a fixed number of steps after a warm-up, and keep a table. Each row of the table adds one fix to the row above:

$$\text{speed-up}_k = \frac{\text{ms per step (row 0)}}{\text{ms per step (row } k)} .$$

The model is `ConvNeXtMini` on EuroSAT with a `DataLoader` that decodes the JPEG files (the setup of lessons 12.1 and 12.2), AdamW, cross-entropy. On the T4 the batch is 256; on a CPU it is 64 and only a few steps run. The 12.1 hand check says what to expect: if the loader is about half of the step, workers are the first fix.
""")
n.code("""
from torchwheel.data import load_eurosat, stratified_split, channel_stats, find_image_root, CLASSES, TensorBatches
from torchwheel.device import seed_everything
from torchwheel.models import ConvNeXtMini
NB_DIR = Path("/content/repo/ch12") if ON_COLAB else Path.cwd()
DATA_DIR = Path(os.environ.get("EUROSAT_DIR", NB_DIR / ".." / ".." / "data" / "eurosat" / "EuroSAT_RGB"))
if not DATA_DIR.is_dir():                                  # EuroSAT: Zenodo record 7711810, MIT, 94.7 MB
    import urllib.request
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip", DATA_DIR.parent / "z.zip")
    with zipfile.ZipFile(DATA_DIR.parent / "z.zip") as zf:
        zf.extractall(DATA_DIR.parent)
X_u8, Y = load_eurosat(DATA_DIR, cache=DATA_DIR.parent / "eurosat_u8.pt")
sp = stratified_split(Y)
tr = torch.tensor(sp["train"])
mean, std = channel_stats(X_u8[tr])                        # train tiles only
print("tiles", tuple(X_u8.shape), X_u8.dtype, "| train", len(tr))
assert X_u8.shape == (27000, 3, 64, 64) and len(tr) == 21_600
""")
n.code("""
from torchvision.io import decode_image, ImageReadMode
from torchvision.transforms import v2
root = find_image_root(DATA_DIR)
FILES, FLAB = [], []
for ci, c in enumerate(CLASSES):                           # same order as the tiles above: class by class
    fs = sorted((root / c).glob("*.jpg"), key=lambda q: q.name)
    FILES += [str(f) for f in fs]
    FLAB += [ci] * len(fs)
assert torch.tensor(FLAB).equal(Y)
tr_files, tr_lab = [FILES[i] for i in tr.tolist()], Y[tr].tolist()
print(len(tr_files), "train JPEG files, e.g.", Path(tr_files[0]).name)
""")
n.code("""
# decode the JPEG on every access (what a real image dataset does), normalise, random flip
TF = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean.tolist(), std.tolist())])
class JpegDS(torch.utils.data.Dataset):
    def __init__(self, files, labels):
        self.files, self.labels = files, labels
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        img = decode_image(self.files[i], mode=ImageReadMode.RGB)
        if torch.rand(1).item() < 0.5:
            img = img.flip(-1)
        return TF(img), self.labels[i]
ds = JpegDS(tr_files, tr_lab)
t0 = time.perf_counter()
_ = [ds[i] for i in range(100)]
us = 1e4 * (time.perf_counter() - t0)
print(f"decode + transform of one tile: {us:.0f} us (lesson 12.1: 471 us on the T4 VM)")
""")
n.code("""
PC = time.perf_counter
BATCH = 256 if GPU else 64
N_WARM, N_MEAS = (5, 30) if GPU else (2, 6)
def sync():
    if GPU:
        torch.accelerator.synchronize()                    # the GPU has finished everything queued before the clock
def flip_aug(x, g):
    flip = (torch.rand(len(x), generator=g) < 0.5).to(x.device)
    return torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
def batches(loader):
    while True:                                            # a fresh iterator each epoch: worker start-up is paid
        yield from loader
print("batch", BATCH, "| warm-up steps", N_WARM, "| timed steps", N_MEAS, "| steps per epoch", len(tr) // BATCH)
""")
n.code("""
ROWS = [dict(name="baseline: workers 0, fp32, eager", workers=0, pin=False, nonblock=False,
             amp=False, cl=False, comp=False, gpu_data=False, new=())]
def add(name, **change):
    keep = {k: v for k, v in ROWS[-1].items() if k not in ("name", "new")}
    ROWS.append({**keep, **change, "name": name, "new": tuple(change)})
add("+ num_workers=2, pin_memory", workers=2, pin=True)
add("+ non_blocking copies", nonblock=True)
add("+ AMP fp16 + GradScaler", amp=True)
add("+ channels_last", cl=True)
add("+ torch.compile", comp=True)
add("+ uint8 data already on the device", gpu_data=True)
WIN = os.name == "nt"                                      # Windows spawns workers: a notebook class cannot be pickled
print(len(ROWS), "rows, each adds ONE change to the row above")
""")
n.code("""
def make_loader(cfg):
    if cfg["gpu_data"]:                                    # decoded uint8 tiles in memory: no JPEG, no workers
        args = (X_u8[tr], Y[tr], mean, std, BATCH)
        return TensorBatches(*args, shuffle=True, device=DEVICE, augment=flip_aug, drop_last=True)
    kw = dict(batch_size=BATCH, shuffle=True, drop_last=True, num_workers=cfg["workers"])
    return torch.utils.data.DataLoader(ds, pin_memory=cfg["pin"] and GPU, **kw)
def build(cfg):
    seed_everything(0)
    model = ConvNeXtMini().to(DEVICE).train()
    if cfg["cl"]:
        model = model.to(memory_format=torch.channels_last)
    run = torch.compile(model) if cfg["comp"] else model
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return run, opt, torch.amp.GradScaler("cuda", enabled=cfg["amp"])
""")
n.code("""
def train_step(run, opt, scaler, x, y, cfg):
    x, y = x.to(DEVICE, non_blocking=cfg["nonblock"]), y.to(DEVICE, non_blocking=cfg["nonblock"])
    if cfg["cl"]:
        x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["amp"]):
        loss = F.cross_entropy(run(x), y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss
""")
n.md(r"""
### Step 1: profile the baseline

`torch.profiler.profile` records every operator. We label the two halves of the loop with `record_function` (`data_wait` and `train_step`), run four steps after a two-step warm-up, and print the ten most expensive operators. A big `data_wait` next to a small `train_step` means the accelerator is starved. A big `train_step` means the fix lives in the model: precision, memory layout, fusion.
""")
n.code("""
from torch.profiler import profile, ProfilerActivity, record_function
cfg0 = ROWS[0]
run, opt, scaler = build(cfg0)
it = batches(make_loader(cfg0))
for _ in range(2):                                         # warm-up: kernel selection, allocator
    train_step(run, opt, scaler, *next(it), cfg0)
ACTS = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if GPU else [])
with profile(activities=ACTS) as prof:
    for _ in range(4):
        with record_function("data_wait"):
            x, y = next(it)
        with record_function("train_step"):
            train_step(run, opt, scaler, x, y, cfg0)
            sync()
""")
n.code("""
SORT = "self_device_time_total" if GPU else "self_cpu_time_total"
print(prof.key_averages().table(sort_by=SORT, row_limit=10))
""")
n.code("""
from torch.autograd import DeviceType
# on a GPU each label also has a device-side twin with cpu_time_total 0: keep the CPU-side events
cpu_ev = [e for e in prof.events() if e.device_type == DeviceType.CPU]
tot = {k: sum(e.cpu_time_total for e in cpu_ev if e.name == k) / 4 / 1000 for k in ("data_wait", "train_step")}
share = 100 * tot["data_wait"] / (tot["data_wait"] + tot["train_step"])
print(f"per step: data_wait {tot['data_wait']:.1f} ms | train_step {tot['train_step']:.1f} ms")
print(f"the step waits for data {share:.1f} % of the time")
verdict = "loader-bound: fix the data path first" if share > 20 else "compute-bound: look at the model"
print("verdict:", verdict, "| lesson 12.1 (T4, workers 0): 47.6 % of the step is the wait")
assert set(tot) == {"data_wait", "train_step"} and all(v > 0 for v in tot.values())
""")
n.md(r"""
### Step 2: apply the fixes one at a time

`bench` times `N_MEAS` steps after `N_WARM` warm-up steps, wall clock from the first `next()` to a `synchronize()`, so the loader wait is inside the time. The first warm-up step is reported separately: for `torch.compile` it is the compile. The estimated epoch is $\text{steps} \times \text{ms per step}$. On a CPU the rows that need a GPU print `GPU only, skipped on CPU`.
""")
n.code("""
def bench(cfg):
    run, opt, scaler = build(cfg)
    it = batches(make_loader(cfg))
    times = []
    for i in range(N_WARM + N_MEAS):
        sync(); t0 = PC()
        x, y = next(it)
        train_step(run, opt, scaler, x, y, cfg)
        sync(); times.append(PC() - t0)
    steady = sorted(times[N_WARM:])[N_MEAS // 2]           # median of the timed steps
    return dict(ms=1000 * steady, first_s=times[0])
GPU_KEYS = ("pin", "nonblock", "amp", "cl", "comp")
def effective(cfg):                                        # on a CPU the GPU-only switches stay off
    return cfg if GPU else {**cfg, **{k: False for k in GPU_KEYS}}
def skip_reason(cfg):
    if not GPU and cfg["new"] and set(cfg["new"]) <= set(GPU_KEYS):
        return GPU_ONLY
    if WIN and cfg["workers"] > 0 and not cfg["gpu_data"]:
        return "needs fork workers (Linux/Colab); Windows cannot pickle a notebook class"
""")
n.code("""
RES = {}
for cfg in ROWS:
    why = skip_reason(cfg)
    if why:
        RES[cfg["name"]] = why
        print(f"{cfg['name']:36s} {why}")
        continue
    RES[cfg["name"]] = bench(effective(cfg))
    r = RES[cfg["name"]]
    print(f"{cfg['name']:36s} {r['ms']:8.1f} ms/step  (first step {r['first_s']:.2f} s)", flush=True)
""")
n.code("""
base = RES[ROWS[0]["name"]]["ms"]
spe = len(tr) // BATCH
print(f"{'row':36s} {'ms/step':>8} {'epoch s':>8} {'speed-up':>9}")
for cfg in ROWS:
    r = RES[cfg["name"]]
    if isinstance(r, str):
        print(f"{cfg['name']:36s} {'-':>8} {'-':>8} {'-':>9}   {r}")
        continue
    note = f"   compile {r['first_s'] - r['ms'] / 1000:.1f} s, paid once" if cfg["comp"] else ""
    print(f"{cfg['name']:36s} {r['ms']:8.1f} {spe * r['ms'] / 1000:8.2f} {base / r['ms']:8.2f}x{note}")
assert base > 0 and len([r for r in RES.values() if not isinstance(r, str)]) >= 2
""")
n.md(r"""
How to read it: each row is the value of one fix on this machine, so the gap between two neighbouring rows is what that fix is worth here. On the T4 the first fix removes the wait for the JPEG decoder, the next three shrink the GPU's own work, and the last row removes the decoder altogether. On a CPU there is no host-to-device copy, no tensor core, no fp16 speed and no compile win worth waiting for, so only the rows that mean something run: the JPEG loader, the workers (on Linux; Windows cannot start them from a notebook class) and the in-memory uint8 tiles. That is the honest CPU answer: **the profile tells you which fix is worth trying, and on a CPU the answer is mostly the data path.** One short run is a demonstration of the method. The measured table is Experiment 12.9.
""")

# ---- close ----------------------------------------------------------------------------
n.md(r"""
## What the experiment measured: 12.9

`../experiments/e12_9.ipynb` runs the same seven rows on a Colab T4 (Tesla T4, 2 vCPUs, torch 2.14.1+cu130): `ConvNeXtMini`, batch 256, AdamW, 1 warm-up epoch and 3 timed epochs per row, the median of the 3, 84 steps per epoch, one seed. Source: `e_runs/e12_9_results.json`.

| row (cumulative) | epoch time | speed-up |
|---|---|---|
| baseline: workers 0, fp32, eager | 15.46 s | 1.00x |
| + num_workers=2, pin_memory | 14.82 s | 1.04x |
| + non_blocking copies | 14.71 s | 1.05x |
| + AMP fp16 + GradScaler | 10.61 s | 1.46x |
| + channels_last | 10.81 s | 1.43x |
| + torch.compile | 10.45 s | 1.48x (50.9 s compile, paid once) |
| + uint8 data on the GPU | 3.38 s | 4.58x |

The answer of the file: halved, yes, and only with the last row (4.58x). The accuracy column of that file (val accuracy after 4 epochs, 1 seed, 80.15 % to 84.59 %) shows that nothing broke, not which row is better. **Be honest about the absolute numbers.** The 12.1 profile run (`e_runs/e12_results.json`) measured 24.0 s per epoch for the same baseline, and 1.75x for two workers, on a different Colab VM; Experiment 12.9 measured 15.46 s and 1.04x for workers. The fix that matters depends on the VM's CPU: a slower CPU makes the JPEG decoder the bottleneck, a faster one hides it. The same reasoning explains why AMP gave 2.67x on the isolated model step in 12.3 and only 1.46x on the whole epoch here: the epoch also contains the loader and the copies. **Profile your own machine before you copy anyone's table.**
""")
n.code("""
E129 = {"baseline": 15.462969031999819, "workers": 14.815157431999978, "nonblock": 14.710731923999447,
        "amp": 10.606190192999748, "channels_last": 10.811408894000124, "compile": 10.44720570499976,
        "gpu_data": 3.378084177999881}                     # e_runs/e12_9_results.json, median epoch seconds
sp = {k: round(E129["baseline"] / v, 2) for k, v in E129.items()}
print("speed-up vs baseline:", sp)
assert round(E129["baseline"], 2) == 15.46 and round(E129["gpu_data"], 2) == 3.38
# Experiment 12.9 shows 1.04, 1.05, 1.46, 1.43, 1.48 and 4.58 times
assert [sp[k] for k in ("workers", "nonblock", "amp", "channels_last", "compile", "gpu_data")] == [1.04, 1.05, 1.46, 1.43, 1.48, 4.58]
assert round(50.94625397600066, 1) == 50.9 and E129["gpu_data"] <= E129["baseline"] / 2
print("12.1 profile run on another VM: 24.0 s baseline, workers x", round(294.029 / 168.39, 2))
assert round(294.029 / 168.39, 2) == 1.75
""")
n.code("""
total_s = time.time() - T_NB
print(f"Notebook runtime: {total_s:.1f} s ({total_s / 60:.1f} min) on {DEVICE}")
""")

n.save(Path(__file__).resolve().parents[1] / "ch12" / "ch12.ipynb")
print("cells:", len(n.cells))
