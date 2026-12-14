"""Source of repo/ch07/ch07.ipynb — Chapter 7: Optimization (SGD, momentum, Adam, AdamW, learning rate, schedules, Muon, init, seeds, optimizers live). Build: py -3.12 repo/_src/ch07.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md("""
# Chapter 7: Optimization, from one update by hand to a three-optimizer race

Every lesson of this chapter has one small example whose numbers you can check on paper. This notebook recomputes them, one section per lesson, and `assert`s that they match what the lesson showed. Each section opens with a short theory cell (the idea, the formula, the hand calculation), then the code.

- 7.1 One update by hand: SGD, momentum, Adam, AdamW on a 2-D bowl.
- 7.2 The learning rate: too small, right, too big.
- 7.3 Warmup and cosine decay, and a learning-rate range test.
- 7.4 Muon on a 2x2 matrix: Newton-Schulz by hand against `torch.optim.Muon`.
- 7.5 Initial scale: how big the activations are ten layers deep.
- 7.6 Seeds: mean, 95 % interval, paired difference.
- 7.7 Live: SGD vs AdamW vs Muon on a small EuroSAT subset, on your CPU.

Everything except 7.7 is made-up toy data and runs in seconds. Section 7.7 needs EuroSAT (it downloads it if it is missing) and takes about two minutes on a laptop CPU.
""")
n.code("""
import sys, os, math, time, inspect
from pathlib import Path

ON_COLAB = "google.colab" in sys.modules
TW = Path("..") / "torchwheel_dev"                      # the course package, one folder up from the notebook
if not TW.exists():                                      # Colab starts in /content, not in the notebook folder
    TW = Path("/content/repo/torchwheel_dev")
sys.path.insert(0, str(TW.resolve()))

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchwheel.stats import mean_ci, paired_diff_ci, t95

torch.set_num_threads(1)                                 # the lesson numbers were made on 1 thread
T_NB = time.time()
D64 = torch.float64
near = lambda a, b, tol=1e-6: abs(a - b) < tol
print("torch", torch.__version__)
assert hasattr(torch.optim, "Muon"), "this chapter needs torch 2.15 or newer (torch.optim.Muon)"
""")

# ---- 7.1 ----------------------------------------------------------------------------
n.md(r"""
## 7.1 One update by hand: SGD, momentum, Adam, AdamW

An optimizer turns the gradient $g$ into a step. Plain SGD walks straight downhill, momentum keeps a running sum so that steps along a steady direction grow, Adam divides each coordinate by its own gradient size, AdamW also shrinks the weights directly instead of through the gradient.

$$w \leftarrow w - \eta g \qquad v \leftarrow \mu v + g,\; w \leftarrow w - \eta v \qquad w \leftarrow w - \eta \frac{\hat m}{\sqrt{\hat v}+\epsilon} \qquad w \leftarrow (1-\eta\lambda)\,w - \eta \frac{\hat m}{\sqrt{\hat v}+\epsilon}$$

The bowl: $f(w) = \tfrac12 (w_1^2 + 100\, w_2^2)$, start $(4, 1)$, so $f = 58$ and $g = (4, 100)$. Hand calculation, SGD with $\eta = 0.015$: $w_2 = 1 - 0.015 \cdot 100 = -0.5$ and $w_1 = 4 - 0.015 \cdot 4 = 3.94$. The steep direction flips sign each step, the flat one barely moves.
""")
n.code("""
A, B = 1.0, 100.0
W0 = (4.0, 1.0)
f = lambda w: 0.5 * (A * w[0] ** 2 + B * w[1] ** 2)
grad = lambda w: (A * w[0], B * w[1])

def torch_run(make, steps=600, **kw):
    w = torch.tensor(W0, dtype=D64, requires_grad=True)
    opt = make([w], **kw)
    path = [tuple(w.detach().tolist())]
    for _ in range(steps):
        opt.zero_grad(); f(w).backward(); opt.step()
        path.append(tuple(w.detach().tolist()))
    return path

# lesson 7.1 shows f(start) = 58 and g(start) = (4, 100)
assert f(W0) == 58.0 and grad(W0) == (4.0, 100.0)
print("f(start) =", f(W0), "| gradient =", grad(W0))
""")
n.code("""
def sgd_hand(lr, steps):
    w, path = list(W0), [tuple(W0)]
    for _ in range(steps):
        g = grad(w)
        w = [w[i] - lr * g[i] for i in range(2)]
        path.append(tuple(w))
    return path

hand = sgd_hand(0.015, 4)
tp = torch_run(torch.optim.SGD, steps=4, lr=0.015)
for i in range(5):
    print(f"step {i}: hand ({hand[i][0]:.4f}, {hand[i][1]:.4f})",
          f" torch ({tp[i][0]:.4f}, {tp[i][1]:.4f})")
# lesson 7.1 shows w2 = 1, -0.5, 0.25, -0.125, 0.0625 and w1 = 3.94, 3.8809 after 1 and 2 steps
assert [round(p[1], 4) for p in hand] == [1.0, -0.5, 0.25, -0.125, 0.0625]
assert [round(hand[1][0], 4), round(hand[2][0], 4)] == [3.94, 3.8809]
assert all(near(hand[i][j], tp[i][j], 1e-9) for i in range(5) for j in range(2))
print("SGD by hand == torch.optim.SGD")
""")
n.code("""
def momentum_hand(lr, mu, steps):
    w, v, path = list(W0), [0.0, 0.0], [tuple(W0)]
    for _ in range(steps):
        g = grad(w)
        v = [mu * v[i] + g[i] for i in range(2)]
        w = [w[i] - lr * v[i] for i in range(2)]
        path.append(tuple(w))
    return path

hand = momentum_hand(0.005, 0.9, 4)
tp = torch_run(torch.optim.SGD, steps=4, lr=0.005, momentum=0.9)
print("hand :", [(round(a, 4), round(b, 4)) for a, b in hand])
# lesson 7.1 shows w after 1..4 steps: (3.98, 0.5) (3.9421, -0.2) (3.8883, -0.73) (3.8204, -0.842)
exp = [(3.98, 0.5), (3.9421, -0.2), (3.8883, -0.73), (3.8204, -0.842)]
assert [(round(a, 4), round(b, 4)) for a, b in hand[1:]] == exp
assert all(near(hand[i][j], tp[i][j], 1e-9) for i in range(5) for j in range(2))
print("momentum by hand == torch.optim.SGD(momentum=0.9)")
""")
n.code("""
def adam_hand(lr, steps, lam=0.0, l2=0.0, b1=0.9, b2=0.999, eps=1e-8):
    w, m, v, path = list(W0), [0.0, 0.0], [0.0, 0.0], [tuple(W0)]
    for t in range(1, steps + 1):
        g = [grad(w)[i] + l2 * w[i] for i in range(2)]            # l2 > 0: Adam with an L2 penalty
        m = [b1 * m[i] + (1 - b1) * g[i] for i in range(2)]
        v = [b2 * v[i] + (1 - b2) * g[i] ** 2 for i in range(2)]
        mh, vh = [x / (1 - b1 ** t) for x in m], [x / (1 - b2 ** t) for x in v]
        w = [(1 - lr * lam) * w[i] - lr * mh[i] / (vh[i] ** 0.5 + eps) for i in range(2)]   # lam: AdamW
        path.append(tuple(w))
    return path

hand = adam_hand(0.1, 3)
tp = torch_run(torch.optim.Adam, steps=3, lr=0.1)
print("Adam step 1:", [round(x, 4) for x in hand[1]], "| step 2:", [round(x, 4) for x in hand[2]])
# lesson 7.1 shows Adam moves 0.1 in both coordinates at step 1, w after 2 steps (3.8001, 0.8004)
assert [round(x, 4) for x in hand[1]] == [3.9, 0.9]
assert [round(x, 4) for x in hand[2]] == [3.8001, 0.8004]
assert all(near(hand[i][j], tp[i][j], 1e-9) for i in range(4) for j in range(2))
print("Adam by hand == torch.optim.Adam")
""")
n.md(r"""
**AdamW against Adam with an L2 penalty.** Made-up decay $\lambda = 0.5$, $\eta = 0.1$, so the shrink factor is $1 - \eta\lambda = 0.95$. With L2 the penalty enters the gradient, $g \to g + \lambda w$, and Adam then divides it away. With AdamW the weight shrinks by 0.95 first, whatever the gradient size. Hand calculation, step 1 of AdamW: $w = 0.95 \cdot (4, 1) = (3.8, 0.95)$, minus the Adam step $(0.1, 0.1)$, gives $(3.7, 0.85)$.
""")
n.code("""
hand_w = adam_hand(0.1, 2, lam=0.5)
hand_l2 = adam_hand(0.1, 2, l2=0.5)
tp_w = torch_run(torch.optim.AdamW, steps=2, lr=0.1, weight_decay=0.5)
tp_l2 = torch_run(torch.optim.Adam, steps=2, lr=0.1, weight_decay=0.5)
print("AdamW step 1:", [round(x, 4) for x in hand_w[1]])
print("Adam+L2 step 1:", [round(x, 4) for x in hand_l2[1]])
# lesson 7.1 shows AdamW step 1 = (3.7, 0.85) and Adam with L2 step 1 = (3.9, 0.9)
assert [round(x, 4) for x in hand_w[1]] == [3.7, 0.85]
assert [round(x, 4) for x in hand_l2[1]] == [3.9, 0.9]
assert all(near(hand_w[i][j], tp_w[i][j], 1e-9) for i in range(3) for j in range(2))
assert all(near(hand_l2[i][j], tp_l2[i][j], 1e-9) for i in range(3) for j in range(2))
print("AdamW by hand == torch.optim.AdamW; L2 by hand == torch.optim.Adam(weight_decay)")
""")
n.md("**The race.** Steps until $f < 0.01$ from the start, same bowl, each optimizer with its lesson learning rate. The paths are drawn after the table.")
n.code("""
CFG = {"sgd": (torch.optim.SGD, dict(lr=0.015)),
       "momentum": (torch.optim.SGD, dict(lr=0.005, momentum=0.9)),
       "adam": (torch.optim.Adam, dict(lr=0.1)),
       "adamw": (torch.optim.AdamW, dict(lr=0.1, weight_decay=0.01))}
PATHS = {k: torch_run(mk_, steps=600, **kw) for k, (mk_, kw) in CFG.items()}
STEPS = {k: next(i for i, p in enumerate(P) if f(p) < 0.01) for k, P in PATHS.items()}
F40 = {k: round(f(P[40]), 3) for k, P in PATHS.items()}
print("steps to f < 0.01:", STEPS)
print("f after 40 steps :", F40)
# lesson 7.1 shows 222 / 44 / 64 / 64 steps and f after 40 steps = 2.388 / 0.036 / 0.719 / 0.665
assert STEPS == {"sgd": 222, "momentum": 44, "adam": 64, "adamw": 64}
assert F40 == {"sgd": 2.388, "momentum": 0.036, "adam": 0.719, "adamw": 0.665}
print("momentum is", round(STEPS["sgd"] / STEPS["momentum"], 2), "times faster than SGD here")
""")
n.code("""
import numpy as np
gx, gy = np.meshgrid(np.linspace(-1, 4.5, 200), np.linspace(-1.2, 1.2, 200))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.contour(gx, gy, 0.5 * (A * gx ** 2 + B * gy ** 2), levels=[0.5, 2, 8, 20, 50], colors="0.8")
for k, P in PATHS.items():
    xs_, ys_ = [p[0] for p in P[:41]], [p[1] for p in P[:41]]
    ax.plot(xs_, ys_, ".-", ms=3, lw=1, label=f"{k}: f={F40[k]}")
ax.set_xlabel("w1 (flat)"); ax.set_ylabel("w2 (steep)"); ax.set_title("First 40 steps on the bowl")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
""")

# ---- 7.2 ----------------------------------------------------------------------------
n.md(r"""
## 7.2 The learning rate: too small, right, too big

On the bowl, one SGD step multiplies each coordinate by a fixed factor: $w_1 \leftarrow (1 - \eta a)\, w_1$ and $w_2 \leftarrow (1 - \eta b)\, w_2$. The run is stable only while $|1 - \eta b| < 1$, that is $\eta < 2/b$.

$$\eta_{\max} = \frac{2}{b} = \frac{2}{100} = 0.02$$

Hand calculation: $\eta = 0.015$ gives $w_2$ factor $-0.5$ (stable, zig-zag); $0.019$ gives $-0.9$; $0.02$ gives $-1.0$ (stays at size 1 forever); $0.021$ gives $-1.1$ (grows). The flat direction pays for the limit: with $\eta = 0.019$ the factor on $w_1$ is $0.981$, so reaching $f<0.01$ takes about 175 steps.
""")
n.code("""
def gd_f(eta, steps, b=B):
    w = list(W0)
    for _ in range(steps):
        w = [w[0] - eta * A * w[0], w[1] - eta * b * w[1]]
    return 0.5 * (A * w[0] ** 2 + b * w[1] ** 2)

ETAS = [0.015, 0.019, 0.02, 0.021]
FACT = [round(1 - e * B, 3) for e in ETAS]
F60 = [gd_f(e, 60) for e in ETAS]
for e, fa, v in zip(ETAS, FACT, F60):
    print(f"eta {e:<6} w2 factor {fa:+.3f}  f after 60 steps {v:.4g}")
# lesson 7.2 shows factors -0.5 -0.9 -1.0 -1.1 and f after 60 steps 1.3045, 0.8007, 50.71, 4.635e6
assert FACT == [-0.5, -0.9, -1.0, -1.1]
assert [round(v, 4) for v in F60[:3]] == [1.3045, 0.8007, 50.7083] and round(F60[3]) == 4635454
""")
n.code("""
def steps_to(eta, b, target=0.01, cap=5000):
    w, t = list(W0), 0
    while 0.5 * (A * w[0] ** 2 + b * w[1] ** 2) >= target and t < cap:
        w = [w[0] - eta * A * w[0], w[1] - eta * b * w[1]]; t += 1
    return t

# lesson 7.2 shows 222 steps at eta 0.015 and 175 at 0.019; at 0.95 of the limit, b = 400 / 1000: 702 / 1758
got = [steps_to(0.015, 100), steps_to(0.019, 100), steps_to(0.00475, 400), steps_to(0.0019, 1000)]
print("steps to f < 0.01:", got)
assert got == [222, 175, 702, 1758]
print("curvature ratio 100 -> 1000 makes the same safe step", round(got[3] / got[1], 1), "x slower")
""")
n.code("""
fig, ax = plt.subplots(figsize=(7, 3.4))
for eta, name in [(0.003, "too small"), (0.015, "right"), (0.021, "too big")]:
    ax.plot([gd_f(eta, t) for t in range(61)], label=f"{name}: eta {eta}")
ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("f(w)")
ax.set_title("One bowl, three learning rates"); ax.legend(); plt.tight_layout(); plt.show()
""")
n.md(r"""
**Exercise from the lesson (made up).** A bowl with $b = 250$ has limit $2/250 = 0.008$. Then $\eta = 0.007$ gives factor $1 - 1.75 = -0.75$ (stable) and $\eta = 0.009$ gives $1 - 2.25 = -1.25$ (diverges).
""")
n.code("""
for eta, want in [(0.007, -0.75), (0.009, -1.25)]:
    fa = 1 - eta * 250
    print(f"b=250 eta {eta}: factor {fa:+.2f} ->", "stable" if abs(fa) < 1 else "diverges")
    assert near(fa, want, 1e-12)             # lesson 7.2 exercise: -0.75 and -1.25
assert near(2 / 250, 0.008, 1e-12)
""")

# ---- 7.3 ----------------------------------------------------------------------------
n.md(r"""
## 7.3 Warmup and cosine decay, and a learning-rate range test

Adam's first steps are as big as $\eta$ in every coordinate, so start small and ramp up (warmup), then let the rate fall to 0 along a half cosine, so the last steps are small and the weights settle.

$$\eta_t = \eta_{\text{peak}}\,\frac{t+1}{W}\;(t<W) \qquad \eta_t = \eta_{\text{peak}}\,\frac12\Bigl(1+\cos\pi\,\frac{t-W}{T-W}\Bigr)\;(t\ge W)$$

Hand calculation with peak 0.01, $W = 30$, $T = 300$: $\eta_0 = 0.01/30 = 0.000333$; $\eta_{15} = 0.01 \cdot 16/30 = 0.005333$; $\eta_{30} = 0.01$; at $t = 165$ the cosine argument is $\pi \cdot 135/270 = \pi/2$, so $\eta = 0.005$; at $t = 300$ it is 0.
""")
n.code("""
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchwheel.optim import warmup_cosine, lr_range_test, build_optimizer

PEAK, WU, TOT = 0.01, 30, 300
def lr_hand(t, peak=PEAK, w=WU, tot=TOT, floor=0.0):
    if t < w:
        return peak * (t + 1) / w
    u = min(max((t - w) / (tot - w), 0.0), 1.0)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * u)))

def lr_curve(make_sched):
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=PEAK)
    sch = make_sched(opt)
    out = [opt.param_groups[0]["lr"]]
    for _ in range(TOT):
        opt.step(); sch.step(); out.append(opt.param_groups[0]["lr"])
    return out

def seq(opt):
    a = LinearLR(opt, start_factor=1 / WU, end_factor=1.0, total_iters=WU - 1)
    b = CosineAnnealingLR(opt, T_max=TOT - WU)
    return SequentialLR(opt, [a, b], milestones=[WU])
""")
n.code("""
c_wheel = lr_curve(lambda o: warmup_cosine(o, TOT, WU))
c_torch = lr_curve(seq)
TS_ = [0, 15, 30, 165, 300]
for t in TS_:
    print(f"t={t:3d}  hand {lr_hand(t):.6f}  torchwheel {c_wheel[t]:.6f}",
          f" SequentialLR {c_torch[t]:.6f}")
# lesson 7.3 shows 0.000333, 0.005333, 0.01, 0.005, 0 at t = 0, 15, 30, 165, 300
assert [round(lr_hand(t), 6) for t in TS_] == [0.000333, 0.005333, 0.01, 0.005, 0.0]
assert max(abs(c_wheel[t] - lr_hand(t)) for t in range(301)) < 1e-12
assert max(abs(c_wheel[t] - c_torch[t]) for t in range(301)) < 1e-12
print("hand == torchwheel.warmup_cosine == LinearLR + CosineAnnealingLR in SequentialLR")
""")
n.code("""
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(c_wheel, label="warmup 30 + cosine to 0"); ax.axvline(WU, color="0.7", ls="--")
ax.set_xlabel("step"); ax.set_ylabel("learning rate"); ax.legend(); plt.tight_layout(); plt.show()
""")
n.md("""
**The toy for 7.3 to 7.6.** Ten Gaussian clusters in 8 dimensions, 50 points each (made up, the Chapter 6 toy with a fresh validation set), and a small net 8-16-16-10.
""")
n.code("""
K, PER, D = 10, 50, 8
g0 = torch.Generator().manual_seed(0)
mu = torch.randn(K, D, generator=g0) * 2
Y = torch.arange(K).repeat_interleave(PER)
X = mu[Y] + torch.randn(K * PER, D, generator=g0) * 1.2
Xv = mu[Y] + torch.randn(K * PER, D, generator=torch.Generator().manual_seed(77)) * 1.2

class Toy(nn.Module):
    def __init__(self, H=16):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(D, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.head = nn.Linear(H, K)
    def forward(self, x):
        return self.head(self.body(x))

def mk(seed):
    torch.manual_seed(seed)
    return Toy()

print(tuple(X.shape), tuple(Xv.shape), "| parameters:", sum(p.numel() for p in mk(1).parameters()))
""")
n.md(r"""
**Learning-rate range test.** Raise the rate by a fixed factor each step, $\eta_i = \eta_{lo}\,\gamma^i$ with $\gamma = (\eta_{hi}/\eta_{lo})^{1/(n-1)}$, and watch the loss. From $10^{-5}$ to $1$ in 100 steps, $\gamma = 1.1233$. The loss falls, bottoms out, then explodes; a safe peak is about a tenth of the rate at the bottom.
""")
n.code("""
from torch.utils.data import DataLoader, TensorDataset
LO, HI, RS = 1e-5, 1.0, 100
GAMMA = (HI / LO) ** (1 / (RS - 1))
print("gamma =", round(GAMMA, 4))
assert round(GAMMA, 4) == 1.1233                                  # lesson 7.3 shows gamma 1.1233
ld = DataLoader(TensorDataset(X, Y), batch_size=64, shuffle=True,
                generator=torch.Generator().manual_seed(101))
pts = lr_range_test(lambda: mk(1), ld, F.cross_entropy, "cpu", lr_min=LO, lr_max=HI,
                    steps=RS, opt_name="adamw")
lrs, ls = [a for a, _ in pts], [b for _, b in pts]
i = min(range(len(ls)), key=lambda j: ls[j])
print(f"{len(pts)} points | lowest loss {ls[i]:.3f} at lr {lrs[i]:.4f}")
print(f"one tenth of that rate: {lrs[i] / 10:.4f}")
""")
n.code("""
# lesson 7.3 shows (seed 1): 100 points, lowest smoothed loss 0.727 at lr 0.1233, one tenth 0.0123
assert len(pts) == 100 and round(lrs[i], 4) == 0.1233 and round(ls[i], 3) == 0.727
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.semilogx(lrs, ls); ax.axvline(lrs[i] / 10, color="C3", ls="--", label="peak = lowest / 10")
ax.set_xlabel("learning rate"); ax.set_ylabel("smoothed loss"); ax.legend()
plt.tight_layout(); plt.show()
""")

# ---- 7.4 ----------------------------------------------------------------------------
n.md(r"""
## 7.4 Muon on a 2x2 matrix

A weight matrix has directions of very different size in its gradient. The SVD $M = U\Sigma V^\top$ splits it into rank-1 pieces $\sigma_i u_i v_i^\top$. SGD keeps the sizes, Adam flattens each entry, Muon replaces $M$ by $UV^\top$: every singular value becomes 1. Newton-Schulz gets there with matrix products only: divide by the Frobenius norm, then repeat $X \leftarrow aX + b(XX^\top)X + c(XX^\top)^2X$ five times with $(a,b,c) = (3.4445, -4.775, 2.0315)$.

Hand calculation, $M = \begin{pmatrix}1.45 & 1.55\\1.55 & 1.45\end{pmatrix}$: $M^\top M$ has eigenvalues 9 and 0.01, so $\sigma = (3, 0.1)$, ratio 30; $UV^\top = \begin{pmatrix}0&1\\1&0\end{pmatrix}$. The torch source says why the real step does not give exactly 1: its coefficients are tuned for speed, so the result is "something like $US'V^\top$ with $S'$ between 0.5 and 1.5" (from the Muon source docstring), here about 0.7 and 1.1. The loud direction starts at $0.999$ and the rare one at $0.033$ (after dividing by $\|M\|_F = 3.0017$).
""")
n.code("""
M = torch.tensor([[1.45, 1.55], [1.55, 1.45]], dtype=D64)
MtM = M.T @ M
ev = torch.linalg.eigvalsh(MtM)
U, S, Vh = torch.linalg.svd(M)
print("M^T M =", MtM.tolist())
print("eigenvalues:", [round(float(e), 4) for e in ev])
print("singular values:", [round(float(s), 4) for s in S])
# lesson 7.4 shows M^T M = [[4.505, 4.495], [4.495, 4.505]], eigenvalues 9 and 0.01, sigma 3 and 0.1, ratio 30
assert torch.allclose(MtM, torch.tensor([[4.505, 4.495], [4.495, 4.505]], dtype=D64))
assert [round(float(e), 4) for e in ev] == [0.01, 9.0]
assert [round(float(s), 4) for s in S] == [3.0, 0.1]
assert near(float(S[0] / S[1]), 30.0, 1e-9)

UVt = U @ Vh
print("U V^T =", [[round(float(x), 4) for x in r] for r in UVt])
assert torch.allclose(UVt.abs(), torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=D64), atol=1e-9)
""")
n.code("""
SIG = inspect.signature(torch.optim.Muon.__init__).parameters
COEF, STEPS_NS = SIG["ns_coefficients"].default, SIG["ns_steps"].default
a, b, c = COEF
print("Muon defaults: coefficients", COEF, "| steps", STEPS_NS)
assert COEF == (3.4445, -4.775, 2.0315) and STEPS_NS == 5          # lesson 7.4 reads the same from the source

fro = float(torch.linalg.matrix_norm(M))
X0 = M / fro
loud = torch.outer(U[:, 0], Vh[0])                                  # unit directions of the two pieces
rare = torch.outer(U[:, 1], Vh[1])
coef = lambda X: (float((X * loud).sum()), float((X * rare).sum()))
print("Frobenius norm", round(fro, 4), "| start (loud, rare):", [round(v, 3) for v in coef(X0)])
assert round(fro, 4) == 3.0017 and [round(v, 3) for v in coef(X0)] == [0.999, 0.033]
""")
n.code("""
Z, hist = X0.clone(), [coef(X0)]
for _ in range(STEPS_NS):
    G = Z @ Z.T
    Z = a * Z + b * (G @ Z) + c * (G @ G @ Z)
    hist.append(coef(Z))
for k, h in enumerate(hist):
    print(f"after {k} steps: loud {h[0]:+.3f}  rare {h[1]:+.3f}")
# lesson 7.4 shows loud 0.999 0.701 1.113 0.720 1.091 0.697 and rare 0.033 0.115 0.388 1.075 0.687 1.129
assert [round(abs(h[0]), 3) for h in hist] == [0.999, 0.701, 1.113, 0.72, 1.091, 0.697]
assert [round(abs(h[1]), 3) for h in hist] == [0.033, 0.115, 0.388, 1.075, 0.687, 1.129]
print("final matrix:", [[round(float(v), 3) for v in r] for r in Z])
""")
n.code("""
p = nn.Parameter(torch.zeros(2, 2))
p.grad = M.float().clone()
torch.optim.Muon([p], lr=1.0, weight_decay=0.0).step()
step = (-p.detach()).double()
print("torch.optim.Muon step :", [[round(float(v), 3) for v in r] for r in step])
print("hand Newton-Schulz    :", [[round(float(v), 3) for v in r] for r in Z])
# lesson 7.4 shows the real Muon step [[-0.205, 0.914], [0.914, -0.205]] (bf16 inside), by hand [[-0.216, 0.913], ...]
assert [round(float(v), 3) for v in Z.flatten()] == [-0.216, 0.913, 0.913, -0.216]
assert float((step - Z).abs().max()) < 0.03
assert [round(float(v), 2) for v in step.flatten()] == [-0.21, 0.91, 0.91, -0.21]
print("max |Muon - hand| =", round(float((step - Z).abs().max()), 4), "(bf16 rounding inside Muon)")
""")
n.md("**What each optimizer does to the singular values of the same step** (learning rate 1, first step on gradient $M$).")
n.code("""
def sv(m):
    return [float(s) for s in torch.linalg.svdvals(m.double())]
q = nn.Parameter(torch.zeros(2, 2)); q.grad = M.float().clone()
torch.optim.Adam([q], lr=1.0).step()
adam_step = (-q.detach()).double()
print("SGD  step singular values:", [round(s, 3) for s in sv(M)])
print("Adam step singular values:", [round(s, 3) for s in sv(adam_step)])
print("Muon ideal U V^T         :", [round(s, 3) for s in sv(UVt)])
print("Muon 5 steps (real step) :", [round(s, 3) for s in sv(step)], "(close to 1, not exact)")
# lesson 7.4 shows SGD (3, 0.1), Adam (2, 0), Muon U V^T (1, 1); 5 Newton-Schulz steps land in 0.7 to 1.13
assert [round(s, 2) for s in sv(M)] == [3.0, 0.1]
assert [round(s, 2) for s in sv(adam_step)] == [2.0, 0.0]
assert [round(s, 3) for s in sv(UVt)] == [1.0, 1.0]
assert all(0.6 < s < 1.2 for s in sv(step))
""")
n.code("""
try:
    torch.optim.Muon([nn.Parameter(torch.zeros(16))])
except ValueError as e:
    print("ValueError:", e)
    # lesson 7.4 shows exactly this message
    want = "Muon only supports 2D parameters whereas we found a parameter with size: "
    assert str(e) == want + "torch.Size([16])"
m = mk(1)
mats = [p for p in m.parameters() if p.ndim == 2 and p is not m.head.weight]
rest = [p for p in m.parameters() if all(p is not q for q in mats)]
print("Muon gets", [tuple(p.shape) for p in mats], "| AdamW gets", [tuple(p.shape) for p in rest])
assert [tuple(p.shape) for p in mats] == [(16, 8), (16, 16)]
""")

# ---- 7.5 ----------------------------------------------------------------------------
n.md(r"""
## 7.5 Initial scale: how big the activations are ten layers deep

A neuron with $n$ inputs of variance 1 and weights of variance $\sigma^2$ has output variance $n\sigma^2$. ReLU keeps half of that. So each layer multiplies the activation variance by $n\sigma^2/2$, and after $L$ layers the size (RMS) is $\sqrt{n\sigma^2/2}^{\,L}$.

$$\mathrm{Var}(z) = n\,\sigma^2 \qquad \text{variance factor per layer } \frac{n\sigma^2}{2} \qquad \sigma^2_{\text{Kaiming}} = \frac{2}{n}$$

Hand calculation with $n = 4$: $\sigma^2 = 1$ gives variance 4, $\sigma^2 = 0.25$ gives 1, $\sigma^2 = 0.0625$ gives 0.25. With width 256 and $\sigma = 1$ the factor is $256/2 = 128$ per layer, so ten layers predict a size of $128^5 \approx 3.4 \cdot 10^{10}$; with $\sigma = 0.01$ the factor is $0.0128$ and the size $0.0128^5 \approx 3.4 \cdot 10^{-10}$; with Kaiming it stays near 1.
""")
n.code("""
g = torch.Generator().manual_seed(5)
MC, nin = 1_000_000, 4
x = torch.randn(MC, nin, generator=g)
rows = []
for s2 in (1.0, 0.25, 1 / 16):
    z = (torch.randn(MC, nin, generator=g) * math.sqrt(s2) * x).sum(1)
    rows.append((s2, nin * s2, float(z.var())))
    print(f"sigma^2 {s2:<7.4f} formula {nin * s2:.2f}  measured {float(z.var()):.3f}")
# lesson 7.5 shows formula 4, 1, 0.25 and measured 3.998, 1.000, 0.251
assert [r[1] for r in rows] == [4.0, 1.0, 0.25]
assert all(abs(r[2] / r[1] - 1) < 0.01 for r in rows)
""")
n.code("""
zs = torch.randn(MC, generator=g)
half = float(F.relu(zs).pow(2).mean())
print("mean of relu(z)^2 for z ~ N(0,1):", round(half, 3))
assert abs(half - 0.5) < 0.01                                       # lesson 7.5 shows 0.498
for s2 in (0.25, 0.5):
    z = (torch.randn(MC, nin, generator=g) * math.sqrt(s2) * x).sum(1)
    pre, post = float(z.pow(2).mean()), float(F.relu(z).pow(2).mean())
    print(f"sigma^2 {s2}: before relu {pre:.3f} (hand {nin * s2}),",
          f"after relu {post:.3f} (hand {nin * s2 / 2})")
    assert abs(pre / (nin * s2) - 1) < 0.01 and abs(post / (nin * s2 / 2) - 1) < 0.01
""")
n.code("""
Wd, L, Bt = 256, 10, 64
rms = lambda t: float(t.float().pow(2).mean().sqrt())

def stack_weights(kind, seed=0):
    gg = torch.Generator().manual_seed(seed)
    std = {"std1": 1.0, "std001": 0.01, "kaiming": math.sqrt(2 / Wd)}[kind]
    return [torch.randn(Wd, Wd, generator=gg) * std for _ in range(L)]

def forward_sizes(ws):
    h = torch.randn(Bt, Wd, generator=torch.Generator().manual_seed(1))
    sizes = [rms(h)]
    for w in ws:
        h = F.relu(h @ w.T); sizes.append(rms(h))
    return sizes

SZ = {k: forward_sizes(stack_weights(k)) for k in ("std1", "std001", "kaiming")}
for k, s in SZ.items():
    print(f"{k:8s} size at layers 0, 5, 10: {s[0]:.3g}  {s[5]:.3g}  {s[10]:.3g}")
""")
n.code("""
# lesson 7.5 shows the size after 10 layers: 2.56e10 (std 1), 2.56e-10 (std 0.01), 0.745 (Kaiming)
assert abs(SZ["std1"][10] / 2.5602e10 - 1) < 1e-3
assert abs(SZ["std001"][10] / 2.5602e-10 - 1) < 1e-3
assert abs(SZ["kaiming"][10] - 0.7451) < 1e-3
for k, s2 in (("std1", 1.0), ("std001", 1e-4), ("kaiming", 2 / Wd)):
    fac = Wd * s2 / 2                                               # variance factor per layer
    print(f"{k:8s} variance factor per layer {fac:g} -> predicted size at layer 10: {fac ** 5:.3g}")
assert [Wd * s2 / 2 for s2 in (1.0, 1e-4, 2 / Wd)] == [128.0, 0.0128, 1.0]
""")
n.code("""
def grad_sizes(kind):
    ps = [w.clone().requires_grad_() for w in stack_weights(kind)]
    h = torch.randn(Bt, Wd, generator=torch.Generator().manual_seed(1))
    for p in ps:
        h = F.relu(h @ p.T)
    h.backward(torch.randn(Bt, Wd, generator=torch.Generator().manual_seed(2)))
    return rms(ps[0].grad), rms(ps[-1].grad)

GS = {k: grad_sizes(k) for k in ("std1", "std001", "kaiming")}
for k, (g1, g10) in GS.items():
    print(f"{k:8s} gradient size, layer 1: {g1:.3g}   layer 10: {g10:.3g}")
# lesson 7.5 shows the layer-1 gradient 1.42e10 (std 1), 1.42e-8 (std 0.01), 4.69 (Kaiming)
assert abs(GS["std1"][0] / 1.4239e10 - 1) < 1e-3
assert abs(GS["std001"][0] / 1.4239e-8 - 1) < 1e-3
assert abs(GS["kaiming"][0] - 4.6886) < 1e-2
""")
n.md(r"""
**What `nn.Linear` does by default.** Weights uniform in $\pm 1/\sqrt{n}$: variance $\frac{1}{3n}$. For $n = 256$ the bound is $0.0625$, the standard deviation $0.0361$, and the variance factor per layer $256 \cdot \frac{1}{3 \cdot 256}/2 = \frac16$. Ten layers shrink the size by $(1/6)^5 \approx 1.3\cdot10^{-4}$.
""")
n.code("""
torch.manual_seed(0)
lin = nn.Linear(Wd, Wd)
bound = 1 / math.sqrt(Wd)
std_def = float(lin.weight.detach().std())
fac = Wd * (1 / (3 * Wd)) / 2
print(f"bound {bound}  std measured {std_def:.4f}  factor per layer {fac:.4f}")
print(f"size after 10 layers: {fac ** 5:.2e}")
# lesson 7.5 shows bound 0.0625, std 0.0361, factor 1/6, size after 10 layers 1.29e-4
assert bound == 0.0625 and abs(std_def - 0.0361) < 1e-3 and near(fac, 1 / 6, 1e-12)
assert abs((1 / 6) ** 5 - 1.286e-4) < 1e-6
""")

# ---- 7.6 ----------------------------------------------------------------------------
n.md(r"""
## 7.6 Seeds: mean, 95 % interval, paired difference

One run is one draw. Run the same recipe with $n$ seeds, report the mean and the half-width of a $t$ interval, and compare two recipes seed by seed, because the same seed shares the same data order and init noise.

$$\bar x \pm t_{n-1}\,\frac{s}{\sqrt n} \qquad d_i = b_i - a_i \qquad \bar d \pm t_{n-1}\,\frac{s_d}{\sqrt n}$$

Hand calculation with three made-up accuracies $0.80, 0.83, 0.86$: mean $0.83$, $s = 0.03$, $s/\sqrt3 = 0.01732$, $t_2 = 4.303$, half-width $0.0745$, interval $[0.755, 0.905]$.
""")
n.code("""
xs = [0.80, 0.83, 0.86]
s = (sum((v - 0.83) ** 2 for v in xs) / 2) ** 0.5
half = 4.303 * s / math.sqrt(3)
ci = mean_ci(xs)
print(f"hand: s {s:.4f}  half {half:.4f}  interval [{0.83 - half:.3f}, {0.83 + half:.3f}]")
print(f"mean_ci: mean {ci['mean']:.3f}  half {ci['half']:.4f}",
      f" lo {ci['lo']:.3f}  hi {ci['hi']:.3f}")
# lesson 7.6 shows s 0.03, se 0.01732, t 4.303, half 0.0745, interval [0.755, 0.905]
assert near(s, 0.03, 1e-9) and round(half, 4) == 0.0745 and near(half, ci["half"], 1e-12)
assert round(ci["lo"], 3) == 0.755 and round(ci["hi"], 3) == 0.905
""")
n.code("""
def run(kind, iseed, oseed, lr=0.0027, muon_lr=0.003, steps=300, bs=64):
    torch.manual_seed(iseed)                       # init; oseed below drives the batch order
    m = Toy()
    name = "adamw" if kind == "adamw" else "muon"
    opt = build_optimizer(m, name, lr, weight_decay=0.01, muon_lr=muon_lr)
    gg = torch.Generator().manual_seed(100 + oseed)
    perm, p = torch.randperm(500, generator=gg), 0
    for _ in range(steps):
        if p + bs > 500:
            perm, p = torch.randperm(500, generator=gg), 0
        bi = perm[p:p + bs]; p += bs
        loss = F.cross_entropy(m(X[bi]), Y[bi])
        opt.zero_grad(); loss.backward(); opt.step()
    o = m(Xv).detach()
    return F.cross_entropy(o, Y).item(), (o.argmax(1) == Y).float().mean().item()

SEEDS = list(range(1, 11))
AL, AA = zip(*[run("adamw", s, s) for s in SEEDS])
print("AdamW val loss, 10 seeds:", [round(v, 3) for v in AL])
""")
n.code("""
# lesson 7.6 shows 0.216 0.217 0.236 0.208 0.232 0.188 0.222 0.203 0.252 0.213, accuracy 91.8 to 95.2 %
assert [round(v, 3) for v in AL] == [0.216, 0.217, 0.236, 0.208, 0.232,
                                     0.188, 0.222, 0.203, 0.252, 0.213]
assert [round(100 * v, 1) for v in AA] == [94.4, 93.2, 93.6, 93.0, 91.8,
                                           95.2, 92.6, 93.8, 91.8, 91.8]

lo_s, hi_s = SEEDS[AL.index(min(AL))], SEEDS[AL.index(max(AL))]
print(f"best seed {lo_s} ({min(AL):.3f}), worst seed {hi_s} ({max(AL):.3f})")
print(f"gap {max(AL) - min(AL):.3f}")
assert (lo_s, hi_s) == (6, 9) and round(max(AL) - min(AL), 3) == 0.063
c3, c10 = mean_ci(list(AL[:3])), mean_ci(list(AL))
print(f"3 seeds : {c3['mean']:.3f} +/- {c3['half']:.3f}")
print(f"10 seeds: {c10['mean']:.3f} +/- {c10['half']:.3f}  [{c10['lo']:.3f}, {c10['hi']:.3f}]")
# lesson 7.6 shows 3 seeds 0.223 +/- 0.027 and 10 seeds 0.2186, half 0.0128, interval [0.2058, 0.2315]
assert round(c3["mean"], 3) == 0.223 and round(c3["half"], 3) == 0.027
assert round(c10["mean"], 4) == 0.2186 and round(c10["half"], 4) == 0.0128
assert [round(c10["lo"], 4), round(c10["hi"], 4)] == [0.2058, 0.2315]
""")
n.md("**What a seed controls.** The seed sets the init and the batch order. Vary only one of them and see which one moves the loss.")
n.code("""
IOL = [run("adamw", s, 1)[0] for s in SEEDS]       # init varies, order fixed
OOL = [run("adamw", 1, s)[0] for s in SEEDS]       # order varies, init fixed
rg = lambda v: max(v) - min(v)
print(f"range: init only {rg(IOL):.3f} | order only {rg(OOL):.3f} | both {rg(AL):.3f}")
# lesson 7.6 shows ranges 0.059 (init), 0.014 (order), 0.063 (both): the init dominates
assert [round(rg(v), 3) for v in (IOL, OOL, AL)] == [0.059, 0.014, 0.063]
""")
n.md(r"""
**Paired difference.** Same ten seeds for AdamW and for Muon (plus AdamW for the head and biases), at their best rates. Compare them seed by seed: $d_i = b_i - a_i$. The pairing removes the part of the noise both recipes share.
""")
n.code("""
BL, BA = zip(*[run("muon", s, s) for s in SEEDS])
print("Muon val loss, 10 seeds :", [round(v, 3) for v in BL])
d = [b - a for a, b in zip(AL, BL)]
cp = paired_diff_ci(list(AL), list(BL))
print(f"mean difference {cp['mean']:+.4f}  half {cp['half']:.4f}")
print(f"interval [{cp['lo']:+.4f}, {cp['hi']:+.4f}]")
# lesson 7.6 shows Muon 0.213 0.238 0.249 0.204 0.227 0.187 0.204 0.190 0.181 0.188, mean difference -0.0105
assert [round(v, 3) for v in BL] == [0.213, 0.238, 0.249, 0.204, 0.227,
                                     0.187, 0.204, 0.19, 0.181, 0.188]
assert [round(v, 3) for v in d] == [-0.003, 0.022, 0.014, -0.004, -0.005,
                                    -0.001, -0.018, -0.013, -0.071, -0.025]
assert round(cp["mean"], 4) == -0.0105
""")
n.code("""
import statistics as st
sa, sb, sd = st.stdev(AL), st.stdev(BL), st.stdev(d)
half_u = t95(18) * math.sqrt((sa ** 2 + sb ** 2) / 10)            # unpaired: df = 18, t = 2.101
print(f"unpaired half-width {half_u:.4f} | paired half-width {cp['half']:.4f}")
print("interval contains 0:", cp["lo"] < 0 < cp["hi"])
print("-> ten seeds cannot separate the two recipes")
# lesson 7.6 shows unpaired half 0.0196, paired half 0.0181, interval [-0.0286, +0.0076]
assert round(half_u, 4) == 0.0196 and round(cp["half"], 4) == 0.0181
assert [round(cp["lo"], 4), round(cp["hi"], 4)] == [-0.0286, 0.0076]
n_need = next(k for k in range(2, 200) if t95(k - 1) * sd / math.sqrt(k) < abs(cp["mean"]))
print("seeds needed for this gap to clear its interval:", n_need)
assert n_need == 25                                                # lesson 7.6 shows 25 seeds (50 runs)
""")

# ---- 7.7 ----------------------------------------------------------------------------
n.md(r"""
## 7.7 Live: SGD vs AdamW vs Muon on a small EuroSAT subset

Now the three optimizers on the rung-2 model of the course ladder, `MLP(hidden=(256,))` on EuroSAT tiles (3 x 64 x 64 = 12288 inputs, 3.1 million parameters). To fit a laptop CPU we use 300 tiles per class (3000 tiles), a few epochs, batch 128, and the schedule of 7.3 (warmup 5 %, cosine to 0) for all three. The recipes are those of Experiment 7.8:

$$\text{SGD: } v \leftarrow 0.9\,v + g \qquad \text{AdamW: } \hat m/(\sqrt{\hat v}+\epsilon) \qquad \text{Muon: } UV^\top \text{ on the 12288x256 matrix, AdamW on the rest}$$

This is a quick look, not a result: one seed, a small subset, no tuning. The honest comparison, with 5 seeds and a paired interval, is Experiment 7.8.
""")
n.code("""
from torchwheel.data import load_eurosat, stratified_split, channel_stats, TensorBatches
from torchwheel.models import MLP
from torchwheel.optim import build_optimizer, Combined

NB_DIR = Path("/content/repo/ch07") if ON_COLAB else Path.cwd()
DEFAULT = NB_DIR / ".." / ".." / "data" / "eurosat" / "EuroSAT_RGB"
DATA_DIR = Path(os.environ.get("EUROSAT_DIR", DEFAULT))
if not DATA_DIR.is_dir():
    import urllib.request, zipfile                    # EuroSAT: Zenodo record 7711810, MIT licence, 94.7 MB
    zip_path = DATA_DIR.parent / "EuroSAT_RGB.zip"
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    print("EuroSAT not found, downloading", zip_path)
    urllib.request.urlretrieve("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip", zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR.parent)
CACHE = DATA_DIR.parent / "eurosat_u8.pt"
print("EuroSAT folder:", DATA_DIR)
""")
n.code("""
X_u8, Yc = load_eurosat(DATA_DIR, cache=CACHE, per_class=300)
sp = stratified_split(Yc)
tr, va = torch.tensor(sp["train"]), torch.tensor(sp["val"])
mean, std = channel_stats(X_u8[tr])                      # train tiles only
print("tiles", tuple(X_u8.shape), "| train", len(tr), "| val", len(va))
assert X_u8.shape == (3000, 3, 64, 64) and len(tr) == 2400 and len(va) == 300
""")
n.md("""
**Why our own Muon here.** `torch.optim.Muon` runs Newton-Schulz in bfloat16, and bfloat16 matrix products are very slow on a laptop CPU (about 30 s per step on the 12288x256 matrix). So on the CPU we write the same optimizer ourselves with the 7.4 iteration in float32: momentum, Nesterov, Newton-Schulz, decoupled weight decay, the same learning-rate scale. On a GPU (Experiment 7.8) we used `torch.optim.Muon` itself.
""")
n.code("""
class MuonFP32(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0.01, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay,
                                      momentum=momentum, ns_steps=ns_steps))

    @staticmethod
    def newton_schulz(g, steps, eps=1e-7):
        a, b, c = COEF                                   # the coefficients read in 7.4
        Z = g.float()
        Z = Z.T if Z.size(0) > Z.size(1) else Z
        Z = Z / Z.norm().clamp(min=eps)
        for _ in range(steps):
            G = Z @ Z.T
            Z = a * Z + (b * G + c * G @ G) @ Z
        return Z.T if g.size(0) > g.size(1) else Z
""")
n.code("""
@torch.no_grad()
def muon_step(self, closure=None):
    for gr in self.param_groups:
        for p in gr["params"]:
            st = self.state[p]
            buf = st.setdefault("buf", torch.zeros_like(p))
            buf.lerp_(p.grad, 1 - gr["momentum"])
            upd = p.grad.lerp(buf, gr["momentum"])             # Nesterov
            upd = self.newton_schulz(upd, gr["ns_steps"])
            scale = math.sqrt(max(1, p.size(0) / p.size(1)))   # same lr scale as torch
            p.mul_(1 - gr["lr"] * gr["weight_decay"])
            p.add_(upd, alpha=-gr["lr"] * scale)

MuonFP32.step = muon_step
""")
n.code("""
w = nn.Parameter(torch.zeros(2, 2))
w.grad = M.float().clone()
MuonFP32([w], lr=1.0, weight_decay=0.0).step()
mine = (-w.detach()).double()
print("MuonFP32 step:", [[round(float(v), 3) for v in r] for r in mine])
# one MuonFP32 step equals the 7.4 hand Newton-Schulz result (float32 against float64)
assert float((mine - Z).abs().max()) < 1e-4
assert float((mine - step).abs().max()) < 0.03             # and the real torch.optim.Muon step
print("MuonFP32 == hand Newton-Schulz of 7.4")
""")
n.code("""
EPOCHS, BATCH, WARM = 6, 128, 0.05
LRS = {"sgd": 0.01, "adamw": 0.003, "muon": 0.005}          # the rates Experiment 7.8 chose on validation

def setup(name, seed=0):
    torch.manual_seed(seed)
    model = MLP(hidden=(256,))
    wd = 5e-4 if name == "sgd" else 0.01
    if name == "muon":                                      # hidden matrix: Muon, the rest: AdamW
        hid = model.body[0].weight
        rest = [p for p in model.parameters() if p is not hid]
        opt = Combined([MuonFP32([hid], lr=LRS["muon"], weight_decay=wd),
                        torch.optim.AdamW(rest, lr=0.003, weight_decay=wd)])
    else:
        kind = {"sgd": "momentum", "adamw": "adamw"}[name]
        opt = build_optimizer(model, kind, LRS[name], weight_decay=wd)
    train = TensorBatches(X_u8[tr], Yc[tr], mean, std, BATCH, shuffle=True, seed=seed)
    val, tot = TensorBatches(X_u8[va], Yc[va], mean, std, 300), EPOCHS * len(train)
    return model, opt, warmup_cosine(opt, tot, int(WARM * tot)), train, val
""")
n.code("""
def train_one(name):
    model, opt, sch, train, val = setup(name)
    losses, t0 = [], time.time()
    for ep in range(EPOCHS):
        for xb, yb in train:
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            losses.append(loss.item())
    with torch.no_grad():
        acc = sum(float((model(xv).argmax(1) == yv).sum()) for xv, yv in val) / len(va)
    return losses, acc, time.time() - t0

torch.set_num_threads(min(4, os.cpu_count() or 1))
RUNS = {}
for name in ("sgd", "adamw", "muon"):
    RUNS[name] = train_one(name)
    ls_, acc_, secs_ = RUNS[name]
    print(f"{name:6s} final loss {ls_[-1]:.3f} | val accuracy {100 * acc_:.1f} % | {secs_:.0f} s")
""")
n.code("""
for name, (ls, acc, secs) in RUNS.items():
    assert all(math.isfinite(v) for v in ls), name
    assert sum(ls[-5:]) / 5 < sum(ls[:5]) / 5, name         # every optimizer lowered the loss
    assert acc > 0.2, name                                   # far above 10 % chance
print("all three trained: finite losses, falling curves, accuracy above chance")
""")
n.code("""
fig, ax = plt.subplots(figsize=(7.5, 3.6))
def sm(v, k=5):
    win = lambda i: v[max(0, i - k + 1):i + 1]
    return [sum(win(i)) / len(win(i)) for i in range(len(v))]

for name, (ls, acc, secs) in RUNS.items():
    ax.plot(sm(ls), label=f"{name}: val {100 * acc:.1f} %")
ax.set_xlabel("step"); ax.set_ylabel("training loss (smoothed)")
ax.set_title("Rung-2 MLP, 3000 tiles")
ax.legend(); plt.tight_layout(); plt.show()
print(f"total notebook time: {time.time() - T_NB:.0f} s")
""")
n.md(r"""
## Where to go next: Experiment 7.8

The curves above are one seed on 3000 tiles. The real question, does the optimizer change the test accuracy by more than the seed noise, is answered in `repo/experiments/e7_8.ipynb` (Experiment 7.8). It uses the full EuroSAT split, a learning rate chosen on validation for each optimizer, 15 epochs, batch 1024 and 5 seeds on a T4 GPU.

Its result, test accuracy, mean $\pm$ 95 % half-width over 5 seeds:

| Optimizer | Test accuracy |
|---|---|
| Muon | 67.50 $\pm$ 0.55 % |
| SGD + momentum | 62.85 $\pm$ 0.57 % |
| AdamW | 60.97 $\pm$ 0.62 % |

Paired differences: Muon minus AdamW is +6.53 points (interval +5.69 to +7.37), AdamW minus SGD is -1.88 points (interval -2.36 to -1.41). Both intervals exclude 0. Run the experiment on Colab with a T4 to reproduce them.
""")

# ---- layout pass: no code line over 100 characters, no code cell over 15 lines --------------
import io, textwrap, tokenize


def _fix_comments(src):
    lines = src.split("\n")
    com = {}
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type == tokenize.COMMENT:
            com[t.start[0] - 1] = t.start[1]
    out = []
    for i, l in enumerate(lines):
        if i in com and len(l) > 100:
            col = com[i]
            ind = len(l) - len(l.lstrip())
            text = l[col:].lstrip("# ").strip()
            for w in textwrap.wrap(text, 96 - ind):
                out.append(" " * ind + "# " + w)
            if l[:col].strip():
                out.append(l[:col].rstrip())
        else:
            out.append(l)
    return "\n".join(out)


def _split(src):
    lines = src.split("\n")
    if len(lines) <= 15:
        return [src]
    cut = [i for i in range(3, len(lines) - 2) if lines[i] == "" and lines[i + 1][:1] not in (" ", "")]
    best = min(cut, key=lambda i: abs(i - len(lines) / 2)) if cut else None
    if best is None:
        return [src]
    return _split("\n".join(lines[:best])) + _split("\n".join(lines[best + 1:]))


new = []
for c in n.cells:
    if c["cell_type"] == "code":
        for part in _split(_fix_comments(c["source"])):
            new.append({**c, "source": part})
    else:
        new.append(c)
n.cells = new

out = Path(__file__).resolve().parent.parent / "ch07" / "ch07.ipynb"
n.save(out)
print("wrote", out, len(n.cells), "cells")
