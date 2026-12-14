"""Source of repo/ch08/ch08.ipynb — Chapter 8: Generalisation (overfitting, weight decay, dropout, norms, augmentation, early stopping, regularisation live). Build: py -3.12 repo/_src/ch08.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md("""
# Chapter 8: Generalisation, from a 12-point toy to six regularisers on EuroSAT

Every lesson of this chapter has one small example whose numbers you can check on paper or in a few seconds of code. This notebook recomputes them, one section per lesson, and `assert`s that they match what the lesson showed. Each section opens with a short theory cell (the idea, the formula, the hand calculation), then the code.

- 8.1 Overfitting on a toy you can see: 12 noisy points, a small net and a big net.
- 8.2 Weight decay and dropout: by hand, then on the same toy.
- 8.3 BatchNorm, LayerNorm and RMSNorm by hand, a 10-layer stack, a small training race.
- 8.4 Augmentation: the 8 symmetries of a square tile, and the transforms v2 facts.
- 8.5 Early stopping: patience by hand, on the toy, and checkpoints.
- 8.6 Live: none / weight decay / dropout / augmentation / early stopping / all on a small EuroSAT subset, on your CPU.

Sections 8.1 to 8.5 use made-up toy data and take about four minutes on one CPU thread (the toy nets train 6000 steps, eight times). Section 8.6 needs EuroSAT (it downloads it if it is missing) and takes about one minute on four threads.
""")
n.code("""
import sys, os, math, time, copy, tempfile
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

torch.set_num_threads(1)                                 # the lesson numbers were made on 1 thread
T_NB = time.time()
near = lambda a, b, tol=1e-6: abs(a - b) < tol
print("torch", torch.__version__)
""")

# ---- 8.1 ----------------------------------------------------------------------------
n.md(r"""
## 8.1 Overfitting on a toy you can see

A model overfits when it fits the noise of its training points instead of the pattern under them. The signature is a **gap**: training loss keeps falling, validation loss does not. We measure it as

$$\text{gap} = L_{\text{val}} - L_{\text{train}}$$

The toy: $y = \sin(2\pi x) + \varepsilon$ with noise $\sigma = 0.3$, $x$ uniform in $[0,1]$, 12 training points, 200 fresh validation points. Even a perfect model cannot go below the noise floor $\sigma^2 = 0.09$ on validation. Two nets, $1 \to H \to H \to 1$ with tanh: $H = 4$ (33 weights) and $H = 64$ (4353 weights).

Counting weights by hand: $(1\cdot H + H) + (H\cdot H + H) + (H \cdot 1 + 1) = H^2 + 4H + 1$. For $H = 4$ that is $16 + 16 + 1 = 33$. Per training point: $33/12 = 2.75$ weights against $4353/12 = 362.75$. The big net has far more freedom than 12 points can pin down.
""")
n.code("""
SIG, STEPS, LR, EVERY = 0.3, 6000, 0.005, 25
g = torch.Generator().manual_seed(1)
XA = torch.rand(48, 1, generator=g)
YA = torch.sin(2 * math.pi * XA) + SIG * torch.randn(48, 1, generator=g)
gv = torch.Generator().manual_seed(999)
XV = torch.rand(200, 1, generator=gv)
YV = torch.sin(2 * math.pi * XV) + SIG * torch.randn(200, 1, generator=gv)
xt, yt = XA[:12], YA[:12]                                # the 12 training points
nparams = lambda H: H * H + 4 * H + 1

# lesson 8.1 shows the first point (0.7576, -1.2771) and the weight counts 33, 321 and 4353
assert (round(xt[0].item(), 4), round(yt[0].item(), 4)) == (0.7576, -1.2771)
assert [nparams(H) for H in (4, 16, 64)] == [33, 321, 4353]
assert [round(nparams(H) / 12, 2) for H in (4, 16, 64)] == [2.75, 26.75, 362.75]
print("weights per training point:", [round(nparams(H) / 12, 2) for H in (4, 16, 64)])
""")
n.code("""
def losses(m):                                           # [train, validation] mean squared error
    m.eval()
    with torch.no_grad():
        out = [((m(x) - y) ** 2).mean().item() for x, y in ((xt, yt), (XV, YV))]
    m.train()
    return out

def make_opt(m, wd):                                     # decay on weight matrices only, not biases
    if wd == 0:
        return torch.optim.Adam(m.parameters(), lr=LR)
    ws = [q for q in m.parameters() if q.ndim > 1]
    bs = [q for q in m.parameters() if q.ndim == 1]
    return torch.optim.AdamW([{"params": ws, "weight_decay": wd},
                              {"params": bs, "weight_decay": 0.0}], lr=LR)
""")
n.code("""
def run(H, wd=0.0, p=0.0, seed=0, steps=STEPS):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(1, H), nn.Tanh(), nn.Dropout(p), nn.Linear(H, H), nn.Tanh(),
                      nn.Dropout(p), nn.Linear(H, 1))
    ws = [q for q in m.parameters() if q.ndim > 1]
    opt = make_opt(m, wd)
    hist = []
    for s in range(steps + 1):
        if s % EVERY == 0:                               # evaluate every 25 steps, before the update
            hist.append([s] + losses(m))
        if s < steps:
            opt.zero_grad(); ((m(xt) - yt) ** 2).mean().backward(); opt.step()
    wn = math.sqrt(sum((q ** 2).sum().item() for q in ws))
    return hist, wn
""")
n.code("""
t0 = time.time()
small, _ = run(4)
big, _ = run(64)
r3 = lambda v: round(v, 3)
for name, h in (("H=4  (33 weights)", small), ("H=64 (4353 weights)", big)):
    print(f"{name}: train {h[-1][1]:.4f}  val {h[-1][2]:.4f}  gap {h[-1][2] - h[-1][1]:.4f}")
# lesson 8.1 shows H=4: train 0.042, val 0.126 and H=64: train 0.001, val 0.402
got = [r3(small[-1][1]), r3(small[-1][2]), r3(big[-1][1]), r3(big[-1][2])]
assert got == [0.042, 0.126, 0.001, 0.402]
assert big[-1][2] > 3 * small[-1][2] and big[-1][1] < small[-1][1]
print(f"({time.time() - t0:.0f} s for two 6000-step runs)")
""")
n.code("""
best = min(big, key=lambda r: r[2])
at = lambda e: next(r for r in big if r[0] == e)
print("big net: best val", round(best[2], 4), "at epoch", best[0], "| end", round(big[-1][2], 4))
# lesson 8.1 shows the best epoch 675 (train 0.046, val 0.103) and marks at 150, 2000, 6000
assert best[0] == 675 and r3(best[2]) == 0.103 and r3(best[1]) == 0.046
assert [r3(x) for x in at(150)[1:]] == [0.047, 0.125]
assert [r3(x) for x in at(2000)[1:]] == [0.038, 0.139]
assert big[-1][2] > 3.5 * best[2]                        # validation ends almost four times its minimum
""")
n.code("""
ep = [r[0] for r in big]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.plot(ep, [r[1] for r in big], label="train")
ax.plot(ep, [r[2] for r in big], label="validation")
ax.axhline(SIG ** 2, color="gray", ls=":", label="noise floor 0.09")
ax.axvline(best[0], color="gray", ls="--", lw=0.8)
ax.set_xlabel("epoch (full batch)"); ax.set_ylabel("mean squared error"); ax.set_ylim(0, 0.6)
ax.set_title("H=64 on 12 points: validation is lowest at epoch 675")
ax.legend(); plt.tight_layout(); plt.show()
""")
n.md(r"""
**The same gap on EuroSAT** (read from the chapter 5 run, rung-2 MLP `MLP(hidden=(256,))`, 10 epochs): the weights are $12288 \cdot 256 + 256 + 256 \cdot 10 + 10 = 3{,}148{,}554$ for $21{,}600$ training tiles, so $145.8$ weights per tile, and at epoch 9 train loss $0.697$ against validation loss $1.095$, a gap of $0.398$. Same shape as the toy: the gap opens with training. Check the arithmetic:
""")
n.code("""
w = 12288 * 256 + 256 + 256 * 10 + 10
# lesson 8.1 shows 3,148,554 weights, 145.77 per tile and a final gap 1.095 - 0.697 = 0.398
assert w == 3148554 and round(w / 21600, 2) == 145.77 and round(1.095 - 0.697, 3) == 0.398
print("EuroSAT MLP:", w, "weights,", round(w / 21600, 1), "per training tile")
""")

# ---- 8.2 ----------------------------------------------------------------------------
n.md(r"""
## 8.2 Weight decay and dropout

**Weight decay** pulls every weight toward 0 a little at each step. With the decoupled form (AdamW) the weight is multiplied by a shrink factor and the gradient step is added separately:

$$w \leftarrow (1 - \eta\lambda)\,w - \eta\,\text{(optimizer step)}$$

With an L2 penalty instead, $\lambda w$ is added to the gradient and Adam then rescales it, so the shrink is no longer $\eta\lambda$. Hand calculation: $w_0 = 2$, gradient 0, $\eta = 0.1$, $\lambda = 0.01$. SGD and AdamW multiply by $1 - 0.001 = 0.999$ each step: $2 \to 1.998 \to 1.996002$. Adam with L2 sees gradient $\lambda w = 0.02$, normalises it to a step of about 1, and moves $0.1$ per step: $2 \to 1.9 \to 1.8$.

**Dropout** with $p = 0.5$ zeroes each activation with probability $p$ and multiplies the survivors by $1/(1-p) = 2$, so the expected value is unchanged: $a = (1,2,3,4)$, mask $(1,0,1,0)$ gives $(2, 0, 6, 0)$. At evaluation time nothing is dropped and nothing is scaled.
""")
n.code("""
LR_, LAM, W0 = 0.1, 0.01, 2.0

def path(make, steps=3):
    p = nn.Parameter(torch.tensor(W0))
    o = make([p])
    out = [W0]
    for _ in range(steps):
        o.zero_grad(); p.grad = torch.zeros(()); o.step(); out.append(float(p.detach()))
    return out

sgd = path(lambda q: torch.optim.SGD(q, lr=LR_, weight_decay=LAM))
adam_l2 = path(lambda q: torch.optim.Adam(q, lr=LR_, weight_decay=LAM))
adamw = path(lambda q: torch.optim.AdamW(q, lr=LR_, weight_decay=LAM))
print("SGD    :", [round(v, 6) for v in sgd])
print("Adam+L2:", [round(v, 4) for v in adam_l2])
print("AdamW  :", [round(v, 6) for v in adamw])
""")
n.code("""
# lesson 8.2 shows SGD and AdamW 2, 1.998, 1.996002, 1.994006 and Adam+L2 2, 1.9, 1.8, 1.701
assert [round(v, 6) for v in sgd] == [2.0, 1.998, 1.996002, 1.994006]
assert [round(v, 6) for v in adamw] == [2.0, 1.998, 1.996002, 1.994006]
assert [round(v, 3) for v in adam_l2] == [2.0, 1.9, 1.8, 1.701]
# the shrink factor is 1 - lr*lambda; after 1000 SGD steps 2 * 0.999^1000 = 0.735
assert near(sgd[1], W0 * (1 - LR_ * LAM)) and round(W0 * 0.999 ** 1000, 3) == 0.735
# Adam+L2 moves 0.1 per step even for a 10 times smaller lambda: the penalty is rescaled away
small_l2 = path(lambda q: torch.optim.Adam(q, lr=LR_, weight_decay=0.001))
assert round(small_l2[-1], 2) == 1.7
print("AdamW shrinks by exactly 1 - lr*lambda; Adam+L2 does not")
""")
n.code("""
import itertools
a = torch.tensor([1.0, 2.0, 3.0, 4.0])
P = 0.5
mask = torch.tensor([1.0, 0.0, 1.0, 0.0])
scaled = a * mask / (1 - P)
masks = torch.tensor(list(itertools.product([0.0, 1.0], repeat=4)))
mean_all = (masks * a / (1 - P)).mean(0)                # all 16 masks, equally likely
print("scaled:", scaled.tolist(), "| sum", a.sum().item(), "->", scaled.sum().item())
print("mean over the 16 masks:", mean_all.tolist())
# lesson 8.2 shows (2, 0, 6, 0), sums 10 and 8, and the mean over all masks equal to (1, 2, 3, 4)
assert scaled.tolist() == [2.0, 0.0, 6.0, 0.0]
assert (a.sum().item(), scaled.sum().item()) == (10.0, 8.0)
assert mean_all.tolist() == [1.0, 2.0, 3.0, 4.0]
""")
n.code("""
torch.manual_seed(1)
d = nn.Dropout(P); d.train()
mc = torch.stack([d(a) for _ in range(100000)]).mean(0)
print("Monte Carlo mean of 100000 dropout draws:", [round(float(v), 3) for v in mc])
d.eval()
# lesson 8.2 shows the 100000-draw mean close to (1, 2, 3, 4) and eval mode leaving a unchanged
assert all(abs(float(x) - float(y)) < 0.03 for x, y in zip(mc, a))
assert d(a).tolist() == [1.0, 2.0, 3.0, 4.0]
# exercise of the lesson: p = 0.2, lr 0.001, lambda 0.1, 1000 steps
assert round((1 - 0.001 * 0.1) ** 1000, 3) == 0.905 and 1 / 0.8 == 1.25
print("keep-scale for p=0.2:", 1 / 0.8, "| 1000 decay steps shrink to", round(0.9999 ** 1000, 3))
""")
n.md(r"""
**On the toy of 8.1.** Same 12 points, same big net, seed 0, three runs: plain, AdamW with decay $\lambda = 1.0$ (weight matrices only, not biases), and dropout $p = 0.1$ after each tanh. The lesson sweeps 7 decay strengths and 4 dropout rates over 3 seeds (mean validation loss 0.437 plain, 0.120 at $\lambda = 1$, 0.152 at $p = 0.1$; too much decay, $\lambda = 10$, gives 0.365 again). Here we check the seed-0 hook.
""")
n.code("""
t0 = time.time()
plain, wn_plain = run(64)
decay, wn_decay = run(64, wd=1.0)
drop, wn_drop = run(64, p=0.1)
rows = (("plain", plain, wn_plain), ("decay 1.0", decay, wn_decay), ("dropout 0.1", drop, wn_drop))
for name, h, wn in rows:
    print(f"{name:11s} train {h[-1][1]:.4f}  val {h[-1][2]:.4f}  weight norm {wn:.1f}")
print(f"({time.time() - t0:.0f} s)")
""")
n.code("""
# lesson 8.2 shows (train, val): plain 0.0012, 0.4019; decay 0.0468, 0.1255; dropout 0.0456, 0.1602
# and weight norms 40.9, 9.1, 26.3
close = lambda h, tr, va: near(h[-1][1], tr, 1e-4) and near(h[-1][2], va, 1e-4)
assert close(plain, 0.0012, 0.4019) and close(decay, 0.0468, 0.1255) and close(drop, 0.0456, 0.1602)
assert [round(x, 1) for x in (wn_plain, wn_decay, wn_drop)] == [40.9, 9.1, 26.3]
assert decay[-1][2] < drop[-1][2] < plain[-1][2]        # on this seed decay beats dropout beats nothing
print("both regularisers raise the training loss and lower the validation loss")
""")

# ---- 8.3 ----------------------------------------------------------------------------
n.md(r"""
## 8.3 BatchNorm, LayerNorm and RMSNorm by hand

A normalisation layer rescales activations so that every layer sees numbers of a similar size. They differ in *what* they average over.

$$\hat x = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \qquad y = \gamma\,\hat x + \beta \qquad \text{RMSNorm: } y = \gamma\,\frac{x}{\sqrt{\tfrac1d\sum x_i^2 + \epsilon}}$$

BatchNorm takes $\mu, \sigma^2$ per feature over the batch; LayerNorm per sample over the features; RMSNorm skips the mean. Hand calculation, batch of 4 samples, feature A $= (2,4,6,8)$: $\mu = 5$, $\sigma^2 = (9+1+1+9)/4 = 5$, so $\hat x_0 = (2-5)/\sqrt5 = -1.3416$. Feature B $= (10,10,20,20)$: $\mu = 15$, $\sigma^2 = 25$, $\hat x = \pm 1$. In training mode BatchNorm also updates running averages with momentum 0.1, using the **unbiased** variance: $\text{rm} = 0.1 \cdot 5 = 0.5$ and $\text{rv} = 0.9 + 0.1 \cdot 20/3 = 1.5667$ for feature A.
""")
n.code("""
X = torch.tensor([[2.0, 10.0], [4.0, 10.0], [6.0, 20.0], [8.0, 20.0]])
EPS = 1e-5
mean, var = X.mean(0), X.var(0, unbiased=False)
xhat = (X - mean) / (var + EPS).sqrt()
bn = nn.BatchNorm1d(2); bn.train()
ybn = bn(X).detach()
print("mean", mean.tolist(), "var", var.tolist())
print("xhat[:, 0]", [round(v, 4) for v in xhat[:, 0].tolist()])
# lesson 8.3 shows mean (5, 15), variance (5, 25), x-hat -1.3416 -0.4472 0.4472 1.3416 and +-1 for B
assert mean.tolist() == [5.0, 15.0] and var.tolist() == [5.0, 25.0]
assert [round(v, 4) for v in xhat[:, 0].tolist()] == [-1.3416, -0.4472, 0.4472, 1.3416]
assert xhat[:, 1].round(decimals=3).tolist() == [-1.0, -1.0, 1.0, 1.0]
assert torch.allclose(ybn, xhat, atol=1e-6)
""")
n.code("""
unb = X.var(0, unbiased=True)
rm1, rv1 = 0.1 * mean, 0.9 + 0.1 * unb
print("running mean", bn.running_mean.tolist())
print("running var", [round(v, 4) for v in bn.running_var.tolist()])
bn.eval()
ye1 = bn(X).detach()
# lesson 8.3 shows running mean (0.5, 1.5), var (1.5667, 4.2333), eval output 1.1984, 4.1312
assert torch.allclose(bn.running_mean, rm1) and torch.allclose(bn.running_var, rv1, atol=1e-6)
assert rm1.tolist() == [0.5, 1.5] and [round(v, 4) for v in rv1.tolist()] == [1.5667, 4.2333]
assert [round(v, 4) for v in ye1[0].tolist()] == [1.1984, 4.1312]
print("eval after 1 batch:", round(ye1[0, 0].item(), 4), "| train:", round(ybn[0, 0].item(), 4))
""")
n.code("""
bn50 = nn.BatchNorm1d(2); bn50.train()
for _ in range(50):
    bn50(X)
bn50.eval()
ye50 = bn50(X).detach()
print("after 50 batches the running mean is", [round(v, 4) for v in bn50.running_mean.tolist()])
# lesson 8.3 shows running mean (4.9742, 14.9227) after 50 batches and eval output -1.1544, -0.8548
assert [round(v, 4) for v in bn50.running_mean.tolist()] == [4.9742, 14.9227]
assert [round(v, 4) for v in ye50[0].tolist()] == [-1.1544, -0.8548]
""")
n.code("""
big256 = nn.BatchNorm1d(256)
assert sum(p.numel() for p in big256.parameters()) == 512
assert sum(b.numel() for b in big256.buffers()) == 513
try:
    nn.BatchNorm1d(2).train()(X[:1])
except ValueError as e:
    assert "Expected more than 1 value per channel" in str(e)
    print("batch of 1 in train mode raises: OK")
""")
n.code("""
XL = torch.tensor([[1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]])
mL, vL = XL.mean(1, keepdim=True), XL.var(1, unbiased=False, keepdim=True)
yl = nn.LayerNorm(4)(XL).detach()
print("LayerNorm: mean", mL.flatten().tolist(), "var", vL.flatten().tolist())
print("row 0:", [round(v, 4) for v in yl[0].tolist()])
print("row 1 identical:", torch.allclose(yl[0], yl[1], atol=1e-4))
# lesson 8.3 shows LayerNorm means (2.5, 25), variances (1.25, 125) and both rows -1.3416 -0.4472 0.4472 1.3416
assert mL.flatten().tolist() == [2.5, 25.0] and vL.flatten().tolist() == [1.25, 125.0]
assert [round(v, 4) for v in yl[0].tolist()] == [-1.3416, -0.4472, 0.4472, 1.3416]
assert torch.allclose(yl[0], yl[1], atol=1e-4)
""")
n.code("""
rn = nn.RMSNorm(4)
yr = rn(XL).detach()
ms = XL[0].pow(2).mean().item()
print("mean square", ms, "rms", round(math.sqrt(ms), 4))
print("output", [round(v, 4) for v in yr[0].tolist()])
# lesson 8.3 shows mean square 7.5, rms 2.7386, output 0.3651 0.7303 1.0954 1.4606, eps None (float32 eps)
assert rn.eps is None and near(ms, 7.5) and round(math.sqrt(ms), 4) == 2.7386
assert [round(v, 4) for v in yr[0].tolist()] == [0.3651, 0.7303, 1.0954, 1.4606]
assert torch.allclose(yr[0], yr[1], atol=1e-5) and round(yr[0].mean().item(), 4) == 0.9129
# RMSNorm keeps the mean: shifting the input by 10 changes the output, LayerNorm's does not
assert not torch.allclose(rn(XL[0] + 10), yr[0], atol=0.1)
assert torch.allclose(nn.LayerNorm(4)(XL[0] + 10), yl[0], atol=1e-4)
assert [n_ for n_, _ in rn.named_parameters()] == ["weight"]
""")
n.md(r"""
**A 10-layer stack.** Without normalisation the default `nn.Linear` init shrinks the activations by about $0.58$ per ReLU layer (7.5), so after 10 layers the root-mean-square size is $\approx 10^{-4}$. One norm after every linear layer pins it near $\sqrt{1/2} = 0.707$, because half of a unit-variance vector is zeroed by the ReLU. Width 256, batch of 64 standard-normal inputs, no biases, 3 seeds.
""")
n.code("""
rms = lambda t: float(t.float().pow(2).mean().sqrt())
W_, L_ = 256, 10

def stack(kind, seed):
    torch.manual_seed(seed)
    layers = [nn.Linear(W_, W_) for _ in range(L_)]
    h = torch.randn(64, W_, generator=torch.Generator().manual_seed(1 + seed))
    norm = {"bn": nn.BatchNorm1d, "ln": nn.LayerNorm, "rms": nn.RMSNorm}.get(kind)
    with torch.no_grad():
        for l_ in layers:
            z = h @ l_.weight.T
            h = F.relu(norm(W_)(z) if norm else z)
    return rms(h)

S = {k: [stack(k, s) for s in (0, 1, 2)] for k in ("none", "bn", "ln", "rms")}
for k, v in S.items():
    print(f"{k:5s} size at layer 10:", [f"{x:.4f}" for x in v])
""")
n.code("""
# lesson 8.3 shows layer-10 sizes per seed: none about 1.6e-4; bn 0.706 0.7088 0.7066;
# ln 0.7327 0.7116 0.707; rms 0.7439 0.7647 0.7199 (means 0.7071, 0.7171, 0.7428)
assert all(x < 2e-4 for x in S["none"]) and 1.5e-4 < S["none"][0] < 1.7e-4
lit = {"bn": [0.706, 0.7088, 0.7066], "ln": [0.7327, 0.7116, 0.707],
       "rms": [0.7439, 0.7647, 0.7199]}
for k, v in lit.items():
    assert all(near(a, b, 1e-4) for a, b in zip(S[k], v)), (k, S[k])
means = {k: sum(S[k]) / 3 for k in lit}
assert [round(means[k], 4) for k in ("bn", "ln", "rms")] == [0.7071, 0.7171, 0.7428]
print("one norm per layer keeps the size near 0.7; none lets it collapse to", f"{S['none'][0]:.1e}")
""")
n.md(r"""
**A small training race.** The lesson's toy: 10 Gaussian blobs in 8 dimensions (50 points each), a net of 2 or 10 hidden layers of width 16 with the norm between `Linear` and `ReLU`, AdamW with learning rate 0.0027, 300 steps, batch 64, 3 seeds, validation loss in eval mode. Depth makes plain nets hard to train and a norm repairs it.
""")
n.code("""
K, PER, DD = 10, 50, 8
gen = torch.Generator().manual_seed(0)
mu = torch.randn(K, DD, generator=gen) * 2
TY = torch.arange(K).repeat_interleave(PER)
TX = mu[TY] + torch.randn(K * PER, DD, generator=gen) * 1.2
VX = mu[TY] + torch.randn(K * PER, DD, generator=torch.Generator().manual_seed(77)) * 1.2
NORM = {"bn": nn.BatchNorm1d, "ln": nn.LayerNorm, "rms": nn.RMSNorm}

def net(nh, kind, H=16):
    ls, d = [], DD
    for _ in range(nh):
        ls += [nn.Linear(d, H)] + ([NORM[kind](H)] if kind != "none" else []) + [nn.ReLU()]
        d = H
    return nn.Sequential(*ls, nn.Linear(d, K))
""")
n.code("""
def train(nh, kind, seed, steps=300, bs=64):
    torch.manual_seed(seed)
    m = net(nh, kind)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0027, weight_decay=0.01)
    gg = torch.Generator().manual_seed(100 + seed)
    perm, p = torch.randperm(500, generator=gg), 0
    for _ in range(steps):
        if p + bs > 500:
            perm, p = torch.randperm(500, generator=gg), 0
        bi = perm[p:p + bs]; p += bs
        opt.zero_grad(); F.cross_entropy(m(TX[bi]), TY[bi]).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return F.cross_entropy(m(VX), TY).item()
""")
n.code("""
t0 = time.time()
KINDS = ("none", "bn", "ln", "rms")
RACE = {(nh, k): [train(nh, k, s) for s in (1, 2, 3)] for nh in (2, 10) for k in KINDS}
for nh in (2, 10):
    print(f"{nh:2d} hidden layers, mean validation loss:",
          {k: round(sum(RACE[nh, k]) / 3, 4) for k in ("none", "bn", "ln", "rms")})
print(f"({time.time() - t0:.0f} s)")
""")
n.code("""
# lesson 8.3 shows 2 layers: none 0.2228 bn 0.1897 ln 0.2407 rms 0.2324
# and 10 layers: none 1.0065 bn 0.3149 ln 0.4583 rms 0.5197
lit = {2: [0.2228, 0.1897, 0.2407, 0.2324], 10: [1.0065, 0.3149, 0.4583, 0.5197]}
for nh in (2, 10):
    got = [sum(RACE[nh, k]) / 3 for k in ("none", "bn", "ln", "rms")]
    assert all(near(a, b, 2e-4) for a, b in zip(got, lit[nh])), (nh, got)
# lesson 8.3 shows at 10 layers the seeds of bn and ln are all below the plain net, rms overlaps
sep = {k: max(RACE[10, k]) < min(RACE[10, "none"]) for k in ("bn", "ln", "rms")}
assert sep == {"bn": True, "ln": True, "rms": False}
print("10 layers, seeds fully separated from the plain net:", sep)
""")

# ---- 8.4 ----------------------------------------------------------------------------
n.md(r"""
## 8.4 Augmentation: the 8 symmetries of a tile

Augmentation shows the model altered copies of the training data that keep the label. A satellite tile has no "up", so flips and 90-degree rotations are free. A square has exactly **8 symmetries** (the dihedral group): 4 rotations, each with or without a flip. Vertical flip is not a ninth one, it equals flip + rotate 180.

Hand calculation on a 3x3 tile with entries 1 to 9: the 1 can land in 4 corners and then the 2 in 2 neighbouring side cells, $4 \cdot 2 = 8$ arrangements, one per symmetry. With 1000 tiles that is $8 \cdot 1000 = 8000$ different training images from the same 1000 files. Rotating by 90 degrees counter-clockwise and then flipping a 3x3 tile (1..9, rows 123 / 456 / 789) gives rows 963 / 852 / 741.
""")
n.code("""
G = torch.arange(1, 10).view(3, 3)
op = lambda f, k: (lambda m: torch.rot90(m.flip(-1) if f else m, k, (-2, -1)))
SYM = [(f, k) for f in (0, 1) for k in range(4)]
NAMES = ["identity", "rotate 90", "rotate 180", "rotate 270", "flip", "flip, rotate 90",
         "flip, rotate 180", "flip, rotate 270"]
syms = [op(f, k)(G) for f, k in SYM]
keys = {tuple(s.flatten().tolist()) for s in syms}
for name, s in zip(NAMES, syms):
    print(f"{name:17s}", s.tolist())
# lesson 8.4 shows 8 distinct arrangements, closed under every flip and rotation
assert len(keys) == 8
assert all(tuple(op(f, k)(a_).flatten().tolist()) in keys for a_ in syms for f, k in SYM)
""")
n.code("""
HF, VF, R90 = G.flip(-1), G.flip(-2), torch.rot90(G, 1, (-2, -1))
# lesson 8.4 shows hflip 321/654/987, vflip 789/456/123, rot90 369/258/147
assert HF.tolist() == [[3, 2, 1], [6, 5, 4], [9, 8, 7]]
assert VF.tolist() == [[7, 8, 9], [4, 5, 6], [1, 2, 3]]
assert R90.tolist() == [[3, 6, 9], [2, 5, 8], [1, 4, 7]]
assert torch.equal(VF, torch.rot90(HF, 2, (-2, -1)))      # vertical flip = flip then rotate 180
posn = lambda m, v: tuple(int(i) for i in (m == v).nonzero()[0])
assert {posn(s, 1) for s in syms} == {(0, 0), (0, 2), (2, 0), (2, 2)}      # 4 corners for the 1
assert len({(posn(s, 1), posn(s, 2)) for s in syms}) == 8                  # then 2 sides for the 2
after = torch.rot90(G, 1, (-2, -1)).flip(-1)
assert after.tolist() == [[9, 6, 3], [8, 5, 2], [7, 4, 1]]
assert [i for i, s in enumerate(syms) if torch.equal(s, after)] == [7] and 8 * 1000 == 8000
print("rotate 90 then flip =", NAMES[7], "->", after.tolist())
""")
n.code("""
import torchvision, torchvision.transforms.v2 as v2
from torchwheel.data import flip_rot90

gt = torch.Generator().manual_seed(0)
tile = torch.randint(1, 256, (3, 64, 64), generator=gt, dtype=torch.uint8)
rot = v2.RandomRotation((90, 90))(tile)
r30 = v2.RandomRotation((30, 30))(tile)
corner = float((r30 == 0).all(0).float().mean())
print("rotation by 90 is exact:", torch.equal(rot, torch.rot90(tile, 1, (-2, -1))))
print("rotation by 30 leaves a black fraction of", round(corner, 4))
# lesson 8.4 shows RandomRotation((90, 90)) equal to torch.rot90, 15.5 % black corners at 30 degrees
assert torch.equal(rot, torch.rot90(tile, 1, (-2, -1)))
assert 0.14 < corner < 0.17 and round(corner, 3) == 0.155
assert torch.equal(v2.RandomHorizontalFlip(1.0)(tile), tile.flip(-1))
assert not hasattr(v2, "RandomRot90")                      # there is no rot90 transform class
""")
n.code("""
px = 48                                                    # a uint8 pixel of the lesson's River tile
sc = px / 255
norm = (sc - 0.3446) / 0.2025                              # the lesson's channel-0 train mean and std
cj = v2.ColorJitter(0.2, 0.2, 0.2)(tile)
tf = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.3446] * 3, [0.2025] * 3)])
out = tf(cj)
print("48 / 255 =", round(sc, 4), "-> normalised", round(norm, 4))
print("jitter keeps", cj.dtype, "| after ToDtype + Normalize", out.dtype)
# lesson 8.4 shows pixel 48 -> 0.1882 -> -0.7723, colour jitter uint8 in and out, float32 3x64x64 at the end
assert round(sc, 4) == 0.1882 and abs(norm - (-0.7723)) < 2e-3
assert cj.dtype == torch.uint8 and out.dtype == torch.float32 and tuple(out.shape) == (3, 64, 64)
""")
n.code("""
hf = v2.RandomHorizontalFlip()
gb = torch.Generator().manual_seed(1)
batch = torch.randint(0, 256, (8, 3, 64, 64), generator=gb, dtype=torch.uint8)
flags = []
for sd in range(6):
    torch.manual_seed(sd)
    ob = hf(batch)
    f8 = [bool((ob[i] != batch[i]).any()) for i in range(8)]
    assert len(set(f8)) == 1                               # ONE coin flip for the whole batch
    flags.append(f8[0])
""")
n.code("""
xf = batch.float() / 255
per = flip_rot90(xf, torch.Generator().manual_seed(0))     # torchwheel: per-sample flip + k * 90
changed = [bool((per[i] != xf[i]).any()) for i in range(8)]
print("v2 on a batch: one draw for all 8 ->", flags, "| flip_rot90: per sample ->", changed)
# lesson 8.4 warns: a transform applied to a whole batch tensor makes ONE random draw for the batch
assert any(flags) and not all(flags) and 0 < sum(changed) < 8
""")
n.md(r"""
**What augmentation did in the lesson** (1-hidden-layer MLP 12288-128-10, 1000 training tiles, 30 epochs, 3 seeds, accuracy at the last epoch): with no augmentation train 95.6 %, validation 44.5 %, gap 51.1 points; with the 8 symmetries train 67.3 %, validation 48.0 %, gap 19.4 points. Strong colour jitter hurt (validation 22.9 %). The 8 symmetries narrow the gap and add a few points; they cost transform time. Section 8.6 repeats this on a smaller run.
""")
n.code("""
# lesson 8.4 shows (train, validation) in %: none 95.57, 44.50; geometry 67.33, 47.97
gap = lambda tr, va: round(tr - va, 1)
assert gap(95.57, 44.50) == 51.1 and gap(67.33, 47.97) == 19.4
print("gap none:", gap(95.57, 44.50), "points | 8 symmetries:", gap(67.33, 47.97), "points")
""")

# ---- 8.5 ----------------------------------------------------------------------------
n.md(r"""
## 8.5 Early stopping and checkpoints

Validation loss falls, bottoms out, then rises (8.1). **Early stopping** evaluates every epoch, remembers the best weights, and stops when the best has not improved for `patience` evaluations in a row, then restores the best weights.

Hand calculation on a made-up validation list $0.52, 0.31, 0.22, 0.19, 0.20, 0.17, 0.18, 0.19, 0.21, \dots$ with patience 3. The counter counts evaluations since the last strict improvement: epoch 5 ($0.20 > 0.19$) counter 1; epoch 6 ($0.17$) a new best, counter back to 0; epochs 7, 8, 9 ($0.18, 0.19, 0.21$) counters 1, 2, 3, stop at epoch 9, best was epoch 6 with $0.17$. Patience 1 would have stopped at epoch 5 and missed the better epoch 6.
""")
n.code("""
MADE = [0.52, 0.31, 0.22, 0.19, 0.20, 0.17, 0.18, 0.19, 0.21, 0.24, 0.28, 0.33]

def walk(vals, patience):
    best, best_ep, cnt = 1e9, 0, 0
    for k, v in enumerate(vals, 1):
        if v < best:
            best, best_ep, cnt = v, k, 0
        else:
            cnt += 1
        if cnt >= patience:
            return k, best, best_ep
    return None, best, best_ep

for P_ in (1, 3, 10):
    stop_, best_, bep_ = walk(MADE, P_)
    print(f"patience {P_:2d}: stop at epoch {stop_}, best {best_} at epoch {bep_}")
""")
n.code("""
# lesson 8.5 shows patience 3: stop 9, best 0.17 at epoch 6; patience 1: stop 5, best 0.19 at epoch 4;
# patience 10: no stop in 12 epochs (counter 6), best epoch 6
assert walk(MADE, 3) == (9, 0.17, 6) and walk(MADE, 1) == (5, 0.19, 4)
assert walk(MADE, 10) == (None, 0.17, 6)
assert 9 - 6 == 3 and (6 + 10) - 6 == 10               # epochs wasted after the best: 3 against 10
print("patience 3 wastes 3 epochs after the best; patience 10 would waste 10")
""")
n.md(r"""
**On the toy of 8.1.** Evaluating every 25 epochs, patience counted in evaluations: 2, 8 and 20 evaluations are 50, 200 and 500 epochs. The plain big net from 8.1 and two more seeds (0, 1, 2) give the full histories; early stopping with a given patience is a walk over each one.
""")
n.code("""
t0 = time.time()
FULL = {0: big}
for sd in (1, 2):
    FULL[sd] = run(64, seed=sd)[0]

def sim(h, P):
    stop, best, bi, cnt = None, 1e9, 0, 0
    for i, r in enumerate(h):
        if r[2] < best: best, bi, cnt = r[2], i, 0
        else: cnt += 1
        if cnt >= P: stop = i; break
    return (h[stop][0] if stop is not None else None), h[bi][0], h[bi][2]

print(f"({time.time() - t0:.0f} s for two more seeds)")
for P_ in (2, 8, 20):
    res = [sim(FULL[s], P_)[:2] for s in (0, 1, 2)]
    print(f"patience {P_ * EVERY:3d} epochs (stop, best epoch):", res)
""")
n.code("""
# lesson 8.5 shows best epochs 675, 950, 575 and best validation 0.1026, 0.0998, 0.1039; plain ends at
# 0.4019, 0.3802, 0.5292 (mean 0.437). Patience 8: stop 875, 1150, 775. Patience 2: stop 75, 75, 625.
# Patience 20: stop 1175, 1450, 1075.
""")
n.code("""
mins = [min(FULL[s], key=lambda r: r[2]) for s in (0, 1, 2)]
assert [m_[0] for m_ in mins] == [675, 950, 575]
assert all(near(m_[2], v, 1e-4) for m_, v in zip(mins, [0.1026, 0.0998, 0.1039]))
ends = [FULL[s][-1][2] for s in (0, 1, 2)]
assert all(near(a_, b_, 1e-4) for a_, b_ in zip(ends, [0.4019, 0.3802, 0.5292]))
assert round(sum(ends) / 3, 3) == 0.437
assert [sim(FULL[s], 8)[0] for s in (0, 1, 2)] == [875, 1150, 775]
assert [sim(FULL[s], 2)[0] for s in (0, 1, 2)] == [75, 75, 625]
assert [sim(FULL[s], 2)[1] for s in (0, 1, 2)] == [25, 25, 575]
assert [sim(FULL[s], 20)[0] for s in (0, 1, 2)] == [1175, 1450, 1075]
print("patience 8 finds the global minimum in all three seeds; patience 2 is fooled in two of them")
""")
n.code("""
def es_run(seed, P, steps=STEPS):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    best, bsd, bep, cnt = 1e9, None, 0, 0
    for s in range(steps + 1):
        if s % EVERY == 0:
            with torch.no_grad():
                v = ((m(XV) - YV) ** 2).mean().item()
            if v < best: best, bsd, bep, cnt = v, copy.deepcopy(m.state_dict()), s, 0
            else: cnt += 1
            if cnt >= P: break
        opt.zero_grad(); ((m(xt) - yt) ** 2).mean().backward(); opt.step()
    m.load_state_dict(bsd)
    return s, bep, m, opt
""")
n.code("""
stop, bep, m_es, opt_es = es_run(0, 8)
with torch.no_grad():
    v_restored = ((m_es(XV) - YV) ** 2).mean().item()
print("stopped at", stop, "| best epoch", bep, "| restored validation loss", round(v_restored, 4))
# lesson 8.5 shows the real loop agreeing with the walk: stop 875, best epoch 675, validation 0.1026
assert (stop, bep) == (875, 675) and near(v_restored, 0.1026, 1e-4)
""")
n.code("""
path = Path(tempfile.mkdtemp()) / "ckpt.pt"
torch.save({"model": m_es.state_dict(), "opt": opt_es.state_dict(), "epoch": stop}, path)
ck = torch.load(path, weights_only=True)                   # numbers and tensors only: safe
m2 = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
o2 = torch.optim.Adam(m2.parameters(), lr=LR)
m2.load_state_dict(ck["model"]); o2.load_state_dict(ck["opt"])
for mm, oo in ((m_es, opt_es), (m2, o2)):                  # 25 more steps on both copies
    for _ in range(25):
        oo.zero_grad(); ((mm(xt) - yt) ** 2).mean().backward(); oo.step()
sd1, sd2 = m_es.state_dict(), m2.state_dict()
same = all(torch.equal(sd1[k], sd2[k]) for k in sd1)
print("resumed run identical to the uninterrupted one:", same, "| checkpoint epoch", ck["epoch"])
# lesson 8.5 shows that model + optimizer state restore a run exactly (resume is bit for bit)
assert same and ck["epoch"] == 875
""")

# ---- 8.6 ----------------------------------------------------------------------------
n.md(r"""
## 8.6 Live: six regularisers on a small EuroSAT subset

Now the real thing, small. The rung-2 model `MLP(hidden=(256,))` (3.1 million weights) on EuroSAT tiles, 200 tiles per class (2000 tiles, 1600 train and 200 validation after the 80/10/10 split), 12 epochs, batch 128, AdamW learning rate 1e-3. Six conditions, the ones of Experiment 8.7:

$$\text{gap} = \text{acc}_{\text{train}} - \text{acc}_{\text{val}} \qquad \text{decay: } w \leftarrow (1 - \eta\lambda) w - \dots,\ \lambda = 1 \qquad \text{dropout } p = 0.3$$

`none`; `decay` (AdamW weight decay 1.0); `dropout` (0.3 after the hidden ReLU); `augment` (random flip + rotation by $k \cdot 90$ degrees per tile, the 8 symmetries of 8.4); `early_stop` (validation every epoch, patience 3, keep the best weights); `all` (the four together). The training accuracy is measured on the un-augmented training tiles in eval mode.

This is **one seed on a small subset, not a result**: the numbers move by a few points with the seed. The honest comparison is Experiment 8.7.
""")
n.code("""
from torchwheel.data import load_eurosat, stratified_split, channel_stats, TensorBatches
from torchwheel.models import MLP

NB_DIR = Path("/content/repo/ch08") if ON_COLAB else Path.cwd()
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
""")
n.code("""
CACHE = DATA_DIR.parent / "eurosat_u8.pt"
print("EuroSAT folder:", DATA_DIR)
X_u8, Yc = load_eurosat(DATA_DIR, cache=CACHE, per_class=200)
sp = stratified_split(Yc)
tr, va = torch.tensor(sp["train"]), torch.tensor(sp["val"])
mean, std = channel_stats(X_u8[tr])                      # train tiles only
print("tiles", tuple(X_u8.shape), "| train", len(tr), "| val", len(va))
assert X_u8.shape == (2000, 3, 64, 64) and len(tr) == 1600 and len(va) == 200
""")
n.code("""
torch.set_num_threads(min(4, os.cpu_count() or 1))        # the live part may use more threads
EPOCHS, BATCH, LR6, WD6, P6, PAT = 12, 128, 1e-3, 1.0, 0.3, 3
CONDS = {                                                # name -> (weight decay, dropout, augment, patience)
    "none": (0.0, 0.0, False, None), "decay": (WD6, 0.0, False, None),
    "dropout": (0.0, P6, False, None), "augment": (0.0, 0.0, True, None),
    "early_stop": (0.0, 0.0, False, PAT), "all": (WD6, P6, True, PAT)}

@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    hit = sum(int((model(x).argmax(1) == y).sum()) for x, y in loader)
    return hit / sum(len(y) for _, y in loader)
""")
n.code("""
def train_epoch(model, opt, train):
    model.train()
    for xb, yb in train:
        opt.zero_grad(); F.cross_entropy(model(xb), yb).backward(); opt.step()

def loaders(aug, seed):
    train = TensorBatches(X_u8[tr], Yc[tr], mean, std, BATCH, shuffle=True, seed=seed,
                          augment=flip_rot90 if aug else None)
    val = TensorBatches(X_u8[va], Yc[va], mean, std, 200)
    plain = TensorBatches(X_u8[tr], Yc[tr], mean, std, 400)      # un-augmented train tiles
    return train, val, plain
""")
n.code("""
def fit(cond, seed=0):
    wd, p, aug, pat = CONDS[cond]
    torch.manual_seed(seed)
    model = MLP(hidden=(256,), dropout=p)
    opt = torch.optim.AdamW(model.parameters(), lr=LR6, weight_decay=wd)
    train, val, plain = loaders(aug, seed)
    best, bsd, bad, ran = -1.0, None, 0, 0
    for ep in range(EPOCHS):
        train_epoch(model, opt, train); ran += 1
        v = accuracy(model, val)
        if pat and v > best: best, bsd, bad = v, copy.deepcopy(model.state_dict()), 0
        elif pat: bad += 1
        if pat and bad >= pat: break                     # patience used up
    if pat: model.load_state_dict(bsd)                   # restore the best
    return dict(train=accuracy(model, plain), val=accuracy(model, val), epochs=ran)
""")
n.code("""
RES, t0 = {}, time.time()
for cond in CONDS:
    t1 = time.time()
    RES[cond] = fit(cond)
    r = RES[cond]
    print(f"{cond:11s} train {100 * r['train']:5.1f} %  val {100 * r['val']:5.1f} %  "
          f"gap {100 * (r['train'] - r['val']):+5.1f}  epochs {r['epochs']:2d}  "
          f"[{time.time() - t1:.0f} s]")
print(f"six runs: {time.time() - t0:.0f} s")
""")
n.code("""
for cond, r in RES.items():
    assert 0.1 < r["val"] <= 1.0 and 0.0 < r["train"] <= 1.0, cond      # above the 10 % chance level
    assert r["epochs"] <= EPOCHS
assert RES["none"]["train"] - RES["none"]["val"] > 0.2          # no regulariser: a large gap opens
assert RES["augment"]["train"] - RES["augment"]["val"] < RES["none"]["train"] - RES["none"]["val"]
print("every run is above chance; the plain run has a large gap, augmentation narrows it")
""")
n.code("""
names = list(RES)
gaps = [100 * (RES[c]["train"] - RES[c]["val"]) for c in names]
vals = [100 * RES[c]["val"] for c in names]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
a1.bar(names, gaps, color="#c96442"); a1.set_ylabel("train - val accuracy (points)")
a1.set_title("Gap: one seed, not a result"); a1.tick_params(axis="x", rotation=30)
a2.bar(names, vals, color="#5b7db1"); a2.set_ylabel("validation accuracy (%)")
a2.set_title("Validation accuracy"); a2.tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.show()
print(f"total notebook time: {time.time() - T_NB:.0f} s")
""")
n.md(r"""
## Where to go next: Experiment 8.7

The bars above are one seed on 2000 tiles. The real question, does a regulariser change the test accuracy by more than the seed noise, is answered in `repo/experiments/e8_7.ipynb` (Experiment 8.7). It uses the full EuroSAT split, 25 epochs, batch 512, AdamW at 1e-3, weight decay 1.0, dropout 0.3, patience 3, and 5 seeds on a T4 GPU, with paired differences against `none`.

Its result, test accuracy, mean $\pm$ 95 % half-width over 5 seeds, and the gap train minus validation:

| Condition | Test accuracy | Gap (points) | Difference vs none, points [95 % interval] | Verdict |
|---|---|---|---|---|
| none | 63.28 $\pm$ 0.58 % | 22.25 | reference | reference |
| decay | 63.95 $\pm$ 0.45 % | 17.37 | +0.67 [+0.12, +1.22] | real gain |
| dropout | 64.64 $\pm$ 0.28 % | 20.58 | +1.36 [+0.77, +1.95] | real gain |
| augment | 65.55 $\pm$ 0.71 % | 2.55 | +2.27 [+1.48, +3.06] | real gain |
| early_stop | 62.14 $\pm$ 1.33 % | 18.26 | -1.14 [-2.86, +0.58] | not distinguishable from 0 |
| all | 65.59 $\pm$ 0.42 % | 0.54 | +2.30 [+1.45, +3.15] | real gain |

Augmentation closes almost the whole gap and gives the largest single gain; dropout and decay add small but real points; early stopping, with patience 3 on a noisy validation curve, cannot be told apart from doing nothing; all four together reach 65.59 %, no better than augmentation alone within the noise. Run the experiment on Colab with a T4 to reproduce them.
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

out = Path(__file__).resolve().parent.parent / "ch08" / "ch08.ipynb"
n.save(out)
print("wrote", out, len(n.cells), "cells")
