"""Source of repo/extras/x3_diffusion.ipynb - Extra X3: a tiny diffusion model on 32x32 EuroSAT tiles (Colab T4, CPU smoke fallback). Build: py -3.12 repo/_src/x3_diffusion.py"""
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
# Extra X3: a tiny diffusion model on 32x32 EuroSAT tiles (Colab T4)

X1 added noise to a tile in one jump. X2 trained a network to predict that noise and ran the reverse chain on a 2-D ring. This notebook puts the two together on real pictures: **the same schedule, the same loss, the same two algorithms, a small U-Net instead of a small MLP, and EuroSAT tiles instead of a ring.**

- 1. Recap of X1 and X2, with the lesson numbers re-computed and asserted.
- 2. Data: EuroSAT RGB tiles resized to 32x32, scaled to [-1, 1].
- 3. The model: a small U-Net, GroupNorm + SiLU, sinusoidal time embedding added in every residual block.
- 4. Training with Algorithm 1 (AdamW, fixed seed, loss curve, a checkpoint).
- 5. Sampling with Algorithm 2: 16 tiles from pure noise, snapshots at t = 1000, 750, 500, 250, 0.
- 6. An honest evaluation with no fancy metric: nearest-neighbour check and per-channel mean and std.
- 7. What this toy shows and what it does not.

**Device.** On a Colab T4 the notebook trains for a fixed time budget (12 minutes of training, 15 minutes in total) with fp16 AMP. Without a CUDA GPU it switches to a **CPU smoke version**: 1,000 tiles, a 16-channel U-Net, a few dozen steps. That version only checks that the code runs. **Its pictures and numbers are not results.** The mode is printed by the second cell and the last cell prints the runtime.

**One seed, one run.** Every number below comes from a single seed and a single run.
""")
n.code("""
import sys, os, math, time, copy, gc, tempfile, zipfile
from pathlib import Path
ON_COLAB = "google.colab" in sys.modules
TW = Path("..") / "torchwheel_dev"                        # the course package, one folder up
if not TW.exists():                                        # Colab starts in /content
    TW = Path("/content/repo/torchwheel_dev")
if not TW.exists():                                        # the unpacked course package
    TW = Path("/content/tw")
sys.path.insert(0, str(TW.resolve()))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from torchwheel.data import load_eurosat
print("torch", torch.__version__)
""")
n.code("""
T_NB = time.time()
GPU = torch.cuda.is_available()
DEVICE = torch.device("cuda" if GPU else "cpu")
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
print("device:", DEVICE, "|", torch.cuda.get_device_name(0) if GPU else "no CUDA GPU")
print("MODE:", "FULL (T4 run)" if GPU else "CPU SMOKE (tiny sizes; these numbers are NOT results)")
""")

# ---- 1 recap --------------------------------------------------------------------------
n.md(r"""
## 1. Recap of X1 and X2

**X1, the forward chain.** A linear schedule with $T = 1000$ steps, $\beta_1 = 10^{-4}$ up to $\beta_T = 0.02$. With $\alpha_t = 1 - \beta_t$ and $\bar\alpha_t = \prod_{s \le t} \alpha_s$, one jump from the clean tile $x_0$ to step $t$ is

$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \varepsilon, \qquad \varepsilon \sim \mathcal N(0, I).$$

**X2, the reverse chain.** The network $\varepsilon_\theta(x_t, t)$ predicts the noise that was mixed in.

$$L_{\text{simple}} = \mathbb E_{x_0,\, t,\, \varepsilon}\, \big\| \varepsilon - \varepsilon_\theta(x_t, t) \big\|^2 \quad \text{(Algorithm 1)}$$

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \Big( x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \varepsilon_\theta(x_t, t) \Big) + \sigma_t z, \qquad \sigma_t^2 = \beta_t,\; z = 0 \text{ at } t = 1 \quad \text{(Algorithm 2)}$$

From a prediction we can also read off a guess of the clean value, $\hat x_0 = (x_t - \sqrt{1 - \bar\alpha_t}\, \hat\varepsilon) / \sqrt{\bar\alpha_t}$. Time enters the network through the Transformer sinusoidal embedding $[\sin(t\omega_i), \cos(t\omega_i)]$ with $\omega_i = 10000^{-2i/d}$.

**Hand check (X1 and X2 numbers).** At $t = 100$: $\bar\alpha_{100} = 0.8970$, so $\sqrt{\bar\alpha} = 0.9471$ and $\sqrt{1 - \bar\alpha} = 0.3209$. X2 exercise 2: $x_{100} = 0.948$, a made-up $\hat\varepsilon = 0.7$ gives $\hat x_0 = (0.948 - 0.3209 \cdot 0.7) / 0.9471 = 0.723 / 0.9471 = 0.764$. One reverse step at $t = 100$ on the first pixel of the X2 example, $x_{100} = 0.9288$, $\hat\varepsilon = 0.75$, $z = -0.36$: the factor $\beta_{100} / \sqrt{1 - \bar\alpha_{100}} = 0.002072 / 0.3209 = 0.006457$, mean $= (0.9288 - 0.006457 \cdot 0.75) \cdot 1.001038 = 0.92492$, and $x_{99} = 0.92492 + 0.0455 \cdot (-0.36) = 0.9085$.

The cell below builds the schedule in float64 and asserts all of these numbers.
""")
n.code("""
T = 1000
beta = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
alpha = 1 - beta
abar = torch.cumprod(alpha, 0)                      # abar[t - 1] is the lesson's abar_t
ts = [1, 10, 100, 500, 1000]
print("abar:", [round(float(abar[t - 1]), 7) for t in ts])
assert [round(float(abar[t - 1]), 4) for t in ts[:4]] == [0.9999, 0.9981, 0.8970, 0.0786]
assert round(float(abar[999]), 7) == 0.0000404
tcross = int((abar < 0.5).nonzero()[0]) + 1
print("abar first drops below 0.5 at t =", tcross)
assert tcross == 260
""")
n.code("""
sg, ni = float(abar[99].sqrt()), float((1 - abar[99]).sqrt())
x0hat = (0.948 - ni * 0.7) / sg
print("X2 exercise 2: x0_hat =", round(x0hat, 3))
assert round(sg, 4) == 0.9471 and round(ni, 4) == 0.3209 and round(x0hat, 3) == 0.764
coef = float(beta[99] / (1 - abar[99]).sqrt())
mean = (0.9288 - coef * 0.75) / float(alpha[99].sqrt())
x99 = mean + float(beta[99].sqrt()) * -0.36
print("step t=100:", round(coef, 6), round(mean, 5), round(x99, 4))
assert round(coef, 6) == 0.006457 and round(mean, 5) == 0.92492 and round(x99, 4) == 0.9085
""")
n.code("""
def temb(t, dim):
    \"\"\"Sinusoidal embedding of integer steps t (shape [B]): [sin(t w_i) ..., cos(t w_i) ...].\"\"\"
    i = torch.arange(dim // 2, dtype=torch.float32, device=t.device)
    w = 1 / 10000 ** (2 * i / dim)
    a = t.float()[:, None] * w[None]
    return torch.cat([a.sin(), a.cos()], 1)

e = temb(torch.tensor([100]), 4)[0].tolist()          # X2 lists it as [sin, cos] per frequency
print("embedding of t=100, d=4:", [round(v, 4) for v in [e[0], e[2], e[1], e[3]]])
assert [round(v, 4) for v in [e[0], e[2], e[1], e[3]]] == [-0.5064, 0.8623, 0.8415, 0.5403]
""")
n.md(r"""
Everything matches X1 and X2: the schedule is the same one, so the hand numbers carry over to this notebook. From here on the schedule lives on the device as float32 and the code reads `abar[t - 1]` exactly as above.
""")

# ---- 2 data ---------------------------------------------------------------------------
n.md(r"""
## 2. Data: EuroSAT tiles at 32x32 in [-1, 1]

EuroSAT (Helber et al., MIT licence, Zenodo record 7711810) holds 27,000 Sentinel-2 RGB tiles of 64x64 pixels in 10 land-use classes; the course loaded it in Chapter 4. A diffusion model needs no labels, so we use the pixels only. Two changes:

1. **Resize to 32x32** (bilinear with antialiasing). A tile has 3,072 numbers instead of 12,288, and the network is four times cheaper per step.
2. **Scale to [-1, 1]** with $x = u / 127.5 - 1$. The forward chain ends in $\mathcal N(0, I)$ with zero mean, so the data should be centred as well. This is the scaling of Ho et al. 2020.

We hold out 500 random tiles (seed 0) that are never trained on. Section 6 uses them as a yardstick: "a real tile the model has not seen".
""")
n.code("""
NB_DIR = Path("/content/repo/extras") if ON_COLAB else Path.cwd()
DATA_DIR = Path(os.environ.get("EUROSAT_DIR", NB_DIR / ".." / ".." / "data" / "eurosat" / "EuroSAT_RGB"))
if not DATA_DIR.is_dir() and ON_COLAB:                     # Zenodo record 7711810, 94.7 MB
    import urllib.request
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    zp = DATA_DIR.parent / "EuroSAT_RGB.zip"
    urllib.request.urlretrieve("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip", zp)
    zipfile.ZipFile(zp).extractall(DATA_DIR.parent)
assert DATA_DIR.is_dir(), f"EuroSAT not found at {DATA_DIR}: set EUROSAT_DIR"
PER_CLASS = None if GPU else 100                            # CPU smoke: 1,000 tiles
X64, _ = load_eurosat(DATA_DIR, cache=DATA_DIR.parent / "eurosat_u8.pt", per_class=PER_CLASS)
print("raw tiles", tuple(X64.shape), X64.dtype)
""")
n.code("""
def to32(x):
    parts = [F.interpolate(c.float(), size=32, mode="bilinear", antialias=True) for c in x.split(2048)]
    return torch.cat(parts).round().clamp(0, 255).to(torch.uint8)

X32 = to32(X64)
del X64
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(X32), generator=g)
N_HOLD = 500 if GPU else 100
HOLD, TRAIN = X32[perm[:N_HOLD]].to(DEVICE), X32[perm[N_HOLD:]].to(DEVICE)
print("train", tuple(TRAIN.shape), "| held-out", tuple(HOLD.shape), "| uint8 on", DEVICE)
""")
n.code("""
def to_float(u8):
    return u8.float() / 127.5 - 1                              # uint8 0..255 -> [-1, 1]

def show(x, nrow, ax, title=""):
    \"\"\"x: [N, 3, 32, 32] in [-1, 1]; draw a grid with nrow tiles per row.\"\"\"
    x = ((x.clamp(-1, 1) + 1) / 2).cpu()
    rows = [torch.cat(list(r), 2) for r in x.split(nrow)]
    ax.imshow(torch.cat(rows, 1).permute(1, 2, 0).numpy(), interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")

fig, ax = plt.subplots(figsize=(5, 5))
show(to_float(TRAIN[:16]), 4, ax, "16 real tiles, 32x32")
plt.show()
""")
n.code("""
x = to_float(TRAIN)
DATA_MEAN, DATA_STD = x.mean((0, 2, 3)), x.std((0, 2, 3))
print("train tiles in [-1, 1]: min", float(x.min()), "max", float(x.max()))
print("per-channel mean", [round(float(v), 3) for v in DATA_MEAN])
print("per-channel std ", [round(float(v), 3) for v in DATA_STD])
assert x.min() >= -1 and x.max() <= 1
del x
""")

# ---- 3 model --------------------------------------------------------------------------
n.md(r"""
## 3. The model: a small U-Net

The network must map a noisy tile $x_t$ (3x32x32) and the step $t$ to a noise estimate of the same shape, and the output has to line up pixel by pixel with the input. A **U-Net** does this: it goes down to coarse resolutions (to see the big picture), comes back up, and **skip connections** carry the fine detail from each down level to the matching up level. Our version follows Ho et al. 2020 in its main parts and is much smaller:

- **Levels.** 32x32 with $c_0$ channels, 16x16 with $c_1$, 8x8 with $c_2$. Two stride-2 convolutions go down, two nearest-neighbour upsamplings with a convolution come up. That is 2 down and 2 up.
- **Residual block**, used everywhere: GroupNorm, SiLU, 3x3 conv, **add the time embedding**, GroupNorm, SiLU, 3x3 conv, plus a shortcut. Each block has its own linear layer that turns the shared time vector into a per-channel offset. This is how $t$ reaches every layer.
- **Time.** $t \to$ sinusoidal embedding (X2) $\to$ two linear layers with SiLU between them.
- **Left out** (all in the paper's CIFAR model): self-attention at 16x16, dropout, more blocks per level. They cost time and the budget here is 15 minutes.

We use GroupNorm (not BatchNorm) because the same tile must give the same output whatever else is in the batch; that matters when we sample 16 tiles at a time.

**Shape trace.** 3x32x32 $\to$ conv $\to$ $c_0$x32x32 (skip $s_0$) $\to$ stride 2 $\to$ $c_1$x16x16 (skip $s_1$) $\to$ stride 2 $\to$ $c_2$x8x8 (skip $s_2$) $\to$ middle block $\to$ concat $s_2$ $\to$ up $\to$ concat $s_1$ $\to$ up $\to$ concat $s_0$ $\to$ conv to 3x32x32.
""")
n.code("""
class Res(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(e))[:, :, None, None]       # time embedding, added in every block
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)
""")
n.code("""
def down(c):
    return nn.Conv2d(c, c, 3, 2, 1)                       # halve the resolution

def up(c):
    return nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(c, c, 3, padding=1))

class UNet(nn.Module):
    def __init__(self, ch=64, mult=(1, 2, 2)):
        super().__init__()
        c0, c1, c2 = (ch * m for m in mult)
        self.ch, td = ch, 4 * ch
        self.mlp = nn.Sequential(nn.Linear(ch, td), nn.SiLU(), nn.Linear(td, td))
        self.inp, self.mid = nn.Conv2d(3, c0, 3, padding=1), Res(c2, c2, td)
        self.down = nn.ModuleList([Res(c0, c0, td), Res(c0, c1, td), Res(c1, c2, td)])
        self.dn = nn.ModuleList([down(c0), down(c1), nn.Identity()])
        self.up = nn.ModuleList([Res(2 * c2, c2, td), Res(c2 + c1, c1, td), Res(c1 + c0, c0, td)])
        self.upc = nn.ModuleList([up(c2), up(c1), nn.Identity()])
        self.out = nn.Sequential(nn.GroupNorm(8, c0), nn.SiLU(), nn.Conv2d(c0, 3, 3, padding=1))
""")
n.code("""
def unet_forward(self, x, t):
    e = self.mlp(temb(t, self.ch))
    h, skips = self.inp(x), []
    for blk, dn in zip(self.down, self.dn):
        h = blk(h, e)
        skips.append(h)
        h = dn(h)
    h = self.mid(h, e)
    for blk, upc in zip(self.up, self.upc):
        h = upc(blk(torch.cat([h, skips.pop()], 1), e))
    return self.out(h)

UNet.forward = unet_forward
""")
n.code("""
BASE = 64 if GPU else 16                                   # CPU smoke: a quarter of the width
model = UNet(BASE).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"U-Net base width {BASE}: {n_params:,} parameters")
xb = torch.randn(4, 3, 32, 32, device=DEVICE)
tb = torch.tensor([1, 10, 500, 1000], device=DEVICE)
print("input", tuple(xb.shape), "-> output", tuple(model(xb, tb).shape))
assert model(xb, tb).shape == xb.shape
""")
n.md(r"""
The output has the shape of the input, as it must. One more property worth checking before any training: **the time really reaches the output.** The same noisy tile at $t = 10$ and at $t = 500$ must give different outputs; if it did not, the time path would be broken and the network could not know how much noise to remove.
""")
n.code("""
model.eval()
with torch.no_grad():
    same = torch.randn(1, 3, 32, 32, device=DEVICE).repeat(2, 1, 1, 1)
    out = model(same, torch.tensor([10, 500], device=DEVICE))
diff = float((out[0] - out[1]).abs().mean())
print("mean |output(t=10) - output(t=500)| on the same input:", round(diff, 5))
assert diff > 0
model.train()
""")

# ---- 4 training -----------------------------------------------------------------------
n.md(r"""
## 4. Training with Algorithm 1

Each step: draw a batch of clean tiles $x_0$, a step $t \sim \text{Uniform}\{1, \dots, 1000\}$ per tile, noise $\varepsilon \sim \mathcal N(0, I)$; build $x_t$ with the closed form of X1; take a gradient step on $\| \varepsilon - \varepsilon_\theta(x_t, t) \|^2$. That is all of X2's training loop, with images instead of 2-D points.

Settings, all fixed before the run: AdamW with learning rate $2 \cdot 10^{-4}$ and no weight decay, gradient clipping at norm 1, fp16 autocast with a `GradScaler` on the GPU (a T4 has no fast bf16), the loss computed in float32, seed 0. We also keep an **exponential moving average (EMA)** of the weights, $\theta_{\text{ema}} \leftarrow d\, \theta_{\text{ema}} + (1 - d)\, \theta$ with $d = 0.999$, and sample from the EMA copy. This is not part of Algorithm 1; Ho et al. use it because the raw weights of the last step are noisy. The budget is time, not epochs: a short pilot measures seconds per step, and the number of steps is chosen so that training fits in 12 minutes.
""")
n.code("""
LR, BATCH = 2e-4, 128 if GPU else 32
BUDGET_S, MAX_STEPS = 12 * 60, 8000
abar32, beta32 = abar.float().to(DEVICE), beta.float().to(DEVICE)
torch.manual_seed(0)
np.random.seed(0)

def make_batch(bs):
    x0 = to_float(TRAIN[torch.randint(0, len(TRAIN), (bs,), device=DEVICE)])
    x0 = torch.where(torch.rand(bs, 1, 1, 1, device=DEVICE) < 0.5, x0, x0.flip(3))   # random mirror
    t = torch.randint(1, T + 1, (bs,), device=DEVICE)             # t in 1..1000
    eps = torch.randn_like(x0)
    ab = abar32[t - 1][:, None, None, None]
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps, t, eps
""")
n.code("""
@torch.no_grad()
def ema_update(ema, net, step, d=0.999):
    d = min(d, (1 + step) / (10 + step))                   # short warm-up of the average
    for pe, p in zip(ema.parameters(), net.parameters()):
        pe.lerp_(p, 1 - d)

def train_step(net, opt, scaler):
    xt, t, eps = make_batch(BATCH)
    with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=GPU):
        pred = net(xt, t)
    loss = F.mse_loss(pred.float(), eps)                   # L_simple, in float32
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    return loss.detach()
""")
n.code("""
def mem_mb():
    return torch.cuda.memory_allocated() / 2**20 if GPU else 0.0

def check_flat(step, base):                                # memory must stay flat over steps
    now = mem_mb()
    assert now < base + 200, f"GPU memory grows: {base:.0f} -> {now:.0f} MiB at step {step}"
""")
n.code("""
def train(net, ema, steps):
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=GPU)
    buf = torch.zeros(steps, device=DEVICE)                # one buffer, filled in place: no tensor kept per step
    for step in range(steps):
        buf[step] = train_step(net, opt, scaler)           # detached loss copied into the buffer
        ema_update(ema, net, step)
        if step == 49:
            base = mem_mb()
        if GPU and step > 49 and step % 100 == 0:
            check_flat(step, base)
    assert buf.grad_fn is None and not buf.requires_grad
    return buf.cpu()
""")
n.code("""
# Pilot on a throw-away copy: seconds per step decide the number of steps.
pilot, pilot_ema = copy.deepcopy(model), copy.deepcopy(model)
train(pilot, pilot_ema, 3)                                 # warm-up (CUDA start-up), not timed
if GPU:
    torch.cuda.synchronize()
t0 = time.time()
train(pilot, pilot_ema, 20)
if GPU:
    torch.cuda.synchronize()
sec_per_step = (time.time() - t0) / 20
STEPS = min(MAX_STEPS, int(BUDGET_S / sec_per_step)) if GPU else 60
print(f"{sec_per_step * 1000:.1f} ms per step at batch {BATCH} -> STEPS = {STEPS}")
if not GPU:
    print("CPU smoke: 60 steps only, so the model learns almost nothing. This run checks code, not quality.")
del pilot, pilot_ema
gc.collect()                                               # free the pilot's weights, optimizer state and cached blocks
if GPU:
    torch.cuda.empty_cache()
""")
n.code("""
torch.manual_seed(0)
model = UNet(BASE).to(DEVICE)                              # fresh model, seed first, then the model
ema = copy.deepcopy(model).eval()
t0 = time.time()
losses = train(model, ema, STEPS)
train_s = time.time() - t0
k = max(1, STEPS // 10)
print(f"trained {STEPS} steps in {train_s:.0f} s ({train_s / 60:.1f} min)")
print("mean loss by tenth of the run:", [round(float(c.mean()), 4) for c in losses.split(k)])
assert torch.isfinite(losses).all()
assert losses.device.type == "cpu" and not losses.requires_grad and losses.shape == (STEPS,)
""")
n.code("""
w = max(1, STEPS // 50)
smooth = losses.unfold(0, w, w).mean(1)
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(np.arange(len(smooth)) * w, smooth.numpy())
ax.set_xlabel("training step")
ax.set_ylabel(f"L_simple (mean of {w})")
ax.set_title("Algorithm 1: training loss, one seed, one run")
plt.show()
""")
n.md(r"""
A reference point for reading the curve: a network that always answers $\hat\varepsilon = 0$ has loss $\mathbb E\|\varepsilon\|^2 / 3072 = 1$ per value (X2 showed the same with 4 numbers: MSE 1.6325 for the zero predictor). The loss can never reach 0, because at large $t$ the tile is hidden under the noise and the noise cannot be predicted from it. Next we save the weights as a plain `state_dict` (tensors only) and load them back with `weights_only=True`, the safe loading from Chapter 12, to prove the file holds everything.
""")
n.code("""
CKPT = Path(tempfile.gettempdir()) / ("x3_unet.pt" if GPU else "x3_unet_smoke.pt")
torch.save({"ema": ema.state_dict(), "model": model.state_dict(), "steps": STEPS, "base": BASE}, CKPT)
ck = torch.load(CKPT, weights_only=True, map_location=DEVICE)
net = UNet(ck["base"]).to(DEVICE).eval()
net.load_state_dict(ck["ema"])
with torch.no_grad():
    xt, t, _ = make_batch(8)
    same = torch.equal(net(xt, t), ema(xt, t))
print("saved", CKPT.name, f"{CKPT.stat().st_size / 1e6:.1f} MB | reloaded model gives identical output:", same)
assert same
""")

# ---- 5 sampling -----------------------------------------------------------------------
n.md(r"""
## 5. Sampling with Algorithm 2

Start from pure noise $x_{1000} \sim \mathcal N(0, I)$ and walk $t = 1000, 999, \dots, 1$, applying the reverse step of the recap with $\sigma_t^2 = \beta_t$ and $z = 0$ at the last step. Each tile costs 1,000 network calls; all tiles of a batch share every call. We record the state at the start of the iterations $t = 1000, 750, 500, 250$ and the final $x_0$. The network runs in float32 here, because a small error in $\hat\varepsilon$ is repeated 1,000 times.

On the CPU smoke run the chain is the full 1,000 steps too: the tiny network is cheap enough. The samples will still be noise-like, because 60 training steps teach almost nothing.

We draw `N_SAMPLES` tiles (64 on the GPU, 16 on the CPU) with one fixed seed and show the first 16.
""")
n.code("""
N_SAMPLES = 64 if GPU else 16
bl, al, abl = beta.tolist(), alpha.tolist(), abar.tolist()           # python floats, float64

@torch.no_grad()
def sample(net, n, seed, snaps=(1000, 750, 500, 250)):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(n, 3, 32, 32, device=DEVICE, generator=g)
    out = {}
    for t in range(T, 0, -1):
        if t in snaps:
            out[t] = x.clone()
        eps = net(x, torch.full((n,), t, device=DEVICE))
        mean = (x - bl[t - 1] / math.sqrt(1 - abl[t - 1]) * eps) / math.sqrt(al[t - 1])
        z = torch.randn(x.shape, device=DEVICE, generator=g) if t > 1 else 0
        x = mean + math.sqrt(bl[t - 1]) * z
    out[0] = x
    return out
""")
n.code("""
t0 = time.time()
snap = sample(ema, N_SAMPLES, seed=123)
print(f"sampled {N_SAMPLES} tiles with {T} steps in {time.time() - t0:.0f} s")
print("std of the state at t=1000, 750, 500, 250, 0:", [round(float(snap[t].std()), 3) for t in (1000, 750, 500, 250, 0)])
assert all(torch.isfinite(v).all() for v in snap.values())
assert abs(float(snap[1000].std()) - 1) < 0.1
""")
n.code("""
fig, axs = plt.subplots(5, 1, figsize=(10, 7))
for ax, t in zip(axs, (1000, 750, 500, 250, 0)):
    show(snap[t][:8], 8, ax, f"t = {t}")
plt.tight_layout()
plt.show()
""")
n.code("""
fig, ax = plt.subplots(figsize=(5, 5))
show(snap[0][:16], 4, ax, "16 samples from pure noise (Algorithm 2, T = 1000)")
plt.show()
""")
n.md(r"""
**Few-step sampling.** X2 explained that DDIM-style sampling can reach similar tiles in 20 to 100 network calls instead of 1,000. We do not implement it here: this notebook measures only what we run and verify, the full ancestral chain of Algorithm 2.
""")

# ---- 6 evaluation ---------------------------------------------------------------------
n.md(r"""
## 6. An honest evaluation, with no fancy metric

We do not compute FID or any learned score. Two simple checks, both on numbers we can read.

**Check 1, are the samples copies of training tiles?** For each sample we find the nearest training tile in pixel space and report the distance as the root-mean-square difference per value (RMS, in units of the [-1, 1] scale, so 0 means identical and a distance of 2 is the largest possible). To know what a number means we need two yardsticks measured the same way:

- **train to train**: for 256 random training tiles, the nearest *other* training tile;
- **held-out to train**: for the 500 held-out tiles, the nearest training tile. These are real tiles the model never saw.

If samples were memorised copies, their distances would sit far below the held-out distances, near 0. A copy-flag is any sample whose distance is below the 5th percentile of the train-to-train distances, a threshold fixed before looking at the samples.

**Check 2, colour statistics.** Per-channel mean and std of the samples against the training data. 64 samples are few, so we also print the same statistic for 64 random real tiles: that shows how much a set of 64 real tiles moves by chance.
""")
n.code("""
TRAIN_F = to_float(TRAIN).flatten(1)                               # [N, 3072]

def nn_rms(a, exclude_self=False):
    \"\"\"RMS distance per value from each row of a [M, 3072] to its nearest train tile.\"\"\"
    d = torch.cat([torch.cdist(c, TRAIN_F) for c in a.split(256)]) / math.sqrt(a.shape[1])
    if exclude_self:
        d[torch.arange(len(a)), IDX] = float("inf")
    return d.min(1).values.cpu()

g = torch.Generator().manual_seed(7)
IDX = torch.randperm(len(TRAIN), generator=g)[:256].to(DEVICE)
d_tt = nn_rms(TRAIN_F[IDX], exclude_self=True)
d_ht = nn_rms(to_float(HOLD).flatten(1))
d_st = nn_rms(snap[0].clamp(-1, 1).flatten(1))
""")
n.code("""
def q(d):
    return [round(float(v), 3) for v in (d.min(), d.median(), d.max())]

print("nearest-train RMS distance, [min, median, max]")
print("  train -> other train (256):", q(d_tt))
print("  held-out -> train   (%d):" % len(d_ht), q(d_ht))
print("  samples -> train    (%d):" % len(d_st), q(d_st))
thr = float(d_tt.quantile(0.05))
print(f"copy threshold (5th percentile of train->train) = {thr:.3f}; flagged samples: {int((d_st < thr).sum())} of {len(d_st)}")
noise = torch.randn(len(d_st), 3072, device=DEVICE).clamp(-1, 1)
print("  for scale, pure noise -> train median:", round(float(nn_rms(noise).median()), 3))
""")
n.code("""
def chan(x):
    return [round(float(v), 3) for v in x.mean((0, 2, 3))], [round(float(v), 3) for v in x.std((0, 2, 3))]

real64 = to_float(TRAIN[torch.randperm(len(TRAIN), generator=g)[:N_SAMPLES].to(DEVICE)])
rows = {"train data": (DATA_MEAN.tolist(), DATA_STD.tolist()), "samples": chan(snap[0].clamp(-1, 1)),
        f"{N_SAMPLES} real tiles": chan(real64)}
print("per-channel [R, G, B], values in [-1, 1]")
for name, (m, s) in rows.items():
    print(f"  {name:14s} mean {[round(v, 3) for v in m]}  std {[round(v, 3) for v in s]}")
""")
n.md(r"""
**One seed, one run.** These numbers come from a single training run (seed 0) and a single batch of samples (seed 123). A different seed would give different numbers, and with only this one run we cannot say by how much. No comparison with another model or another setting was made, so none is claimed.
""")

# ---- 7 close --------------------------------------------------------------------------
n.md(r"""
## 7. What this toy shows, and what it does not

**What it shows.** The whole pipeline of X1 and X2 works on real pictures with a small U-Net: the closed form of X1 builds the training input, Algorithm 1 trains on it, Algorithm 2 turns noise into a tile in 1,000 steps, and the snapshots let you watch the picture appear as $t$ falls. The schedule numbers of the lessons (0.9999 ... 0.0000404, the crossing at $t = 260$, 0.764, 0.9085) were asserted in code at the top.

**What it does not show.**
- The two checks above compare samples with the training tiles and with the data statistics. They cannot say whether the samples are *good*: there is no FID, no human rating, no class-aware check.
- The model is tiny, the tiles are 32x32, and the training is short, one seed and one run. Nothing here says how the result scales with a bigger network, longer training, or the 64x64 original tiles.
- The nearest-neighbour check is in raw pixel space: it can find near-copies, but a large distance does not prove a sample is new in any deeper sense.
- On the CPU smoke run, none of the pictures or numbers mean anything.

The cell below prints the measured numbers of this run in one place, then the runtime.
""")
n.code("""
print("mode:", "T4 run" if GPU else "CPU smoke (not results)", "| parameters:", f"{n_params:,}", "| steps:", STEPS)
print(f"final loss (mean of the last {min(100, STEPS)} steps):", round(float(losses[-100:].mean()), 4))
print("median nearest-train RMS: samples", round(float(d_st.median()), 3),
      "| held-out", round(float(d_ht.median()), 3), "| train->train", round(float(d_tt.median()), 3))
total_s = time.time() - T_NB
print(f"Notebook runtime: {total_s:.1f} s ({total_s / 60:.1f} min) on {DEVICE}")
""")

n.save(Path(__file__).resolve().parents[1] / "extras" / "x3_diffusion.ipynb")
print("cells:", len(n.cells))
