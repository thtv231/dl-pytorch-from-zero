"""Source of repo/ch05/ch05.ipynb — Chapter 5: classifiers (logits, softmax, cross-entropy, activations, MLP). Build: py -3.12 repo/_src/ch05.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md("""
# Chapter 5: Classifiers — logits, softmax, cross-entropy, hidden layers

We turn a model's raw outputs into probabilities, score them with cross-entropy, measure the double-softmax bug, see why a network needs activations, count an MLP's parameters by hand, and train rung 2 of the ladder on EuroSAT.

Hand-calculation cells use the same numbers as the theory videos. EuroSAT is read from the cache that Chapter 4 built (the notebook rebuilds it if it is missing).
""")
n.code("""
import sys, os, math
from pathlib import Path

ON_COLAB = "google.colab" in sys.modules
TW = Path("..") / "torchwheel_dev"                      # the course package, one folder up from the notebook
if not TW.exists():                                      # Colab starts in /content, not in the notebook folder
    TW = Path("/content/repo/torchwheel_dev")
sys.path.insert(0, str(TW.resolve()))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

torch.set_num_threads(4)
print("torch", torch.__version__)

# EuroSAT (Zenodo record 7711810, MIT licence, 94.7 MB): EuroSAT_RGB.zip unzips to a folder EuroSAT_RGB with the 10 class folders.
# On your own machine: download it from https://zenodo.org/records/7711810 and set DATA_DIR (or the EUROSAT_DIR variable).
# On Colab the next lines download and unzip it for you.
NB_DIR = Path("/content/repo/ch05") if ON_COLAB else Path.cwd()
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
CACHE = DATA_DIR.parent / "eurosat_u8.pt"      # same cache file as Chapter 4
print("data found:", DATA_DIR.is_dir())

classes = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
files = [f"{c}/{f}" for c in classes for f in sorted(os.listdir(DATA_DIR / c)) if f.endswith(".jpg")]

from torchwheel.data import load_eurosat, stratified_split      # cached loader and the course split (Chapter 4)

X_u8, Y = load_eurosat(DATA_DIR, cache=CACHE)
print(X_u8.shape, X_u8.dtype, Y.shape, "| classes:", len(classes))
""")

# ---- 5.1 ----------------------------------------------------------------------------
n.md("## 5.1 Logits and softmax by hand")
n.code("""
# An untrained Linear(12288, 10) on one real tile (River_1): ten raw scores, called logits.
i_river = files.index("River/River_1.jpg")
tile = X_u8[i_river].float() / 255                       # (3, 64, 64) in [0, 1]
torch.manual_seed(0)
lin = nn.Linear(12288, 10)
with torch.no_grad():
    z = lin(tile.reshape(1, -1))[0]
print("true class:", classes[int(Y[i_river])], "(label", int(Y[i_river]), ")")
print("logits:", [round(float(v), 3) for v in z])
print("sum of logits:", round(float(z.sum()), 2), "| negative ones:", int((z < 0).sum()), "| they are not probabilities")
print("parameters:", sum(p.numel() for p in lin.parameters()), "= 12288 * 10 + 10")
""")
n.code("""
# Softmax by hand on three logits.
z3 = [2.0, 1.0, 0.1]
e = [math.exp(v) for v in z3]
s = sum(e)
print("exp   :", [round(v, 3) for v in e], "| sum", round(sum(round(v, 3) for v in e), 3), "(sum of the rounded values)")
p_hand = [v / s for v in e]
print("hand  :", [round(v, 3) for v in p_hand], "| sum", round(sum(p_hand), 6))
p_torch = torch.softmax(torch.tensor(z3), 0)
print("torch :", [round(float(v), 3) for v in p_torch])
print("logit ratio 2.0 / 1.0 = 2 but probability ratio =", round(p_hand[0] / p_hand[1], 2), "(= e)")
""")
n.code("""
# Adding the same number to every logit changes nothing.
print("softmax(z)      :", [round(float(v), 3) for v in torch.softmax(torch.tensor(z3), 0)])
print("softmax(z + 100):", [round(float(v), 3) for v in torch.softmax(torch.tensor(z3) + 100, 0)])
# ...but the naive formula breaks in float32 at +100: exp(102) overflows.
big = torch.tensor(z3) + 100
naive = torch.exp(big) / torch.exp(big).sum()
print("naive exp / sum at +100:", naive.tolist())
# The stable recipe subtracts the largest logit first: that is what torch.softmax does.
shifted = big - big.max()
print("shifted logits:", [round(float(v), 1) for v in shifted])
print("stable result :", [round(float(v), 3) for v in shifted.exp() / shifted.exp().sum()])
""")
n.code("""
# Scaling the logits (a "temperature") sharpens or flattens the probabilities; the winner stays the same.
for k in (0.5, 1, 2):
    p = torch.softmax(k * torch.tensor(z3), 0)
    print(f"logits x {k}:", [round(float(v), 3) for v in p], "| winner", int(p.argmax()))
""")
n.code("""
# The ten logits of the River tile as probabilities.
p10 = torch.softmax(z, 0)
print("p:", [round(float(v), 3) for v in p10])
print("sum:", round(float(p10.sum()), 3), "| prediction:", classes[int(p10.argmax())], "(wrong: the model is untrained)")
print("probability of the true class River:", round(float(p10[8]), 3), "| uniform guess would be 0.1")
print("-ln p(River) =", round(-math.log(float(p10[8])), 3), "| ln 10 =", round(math.log(10), 3))
""")
n.code("""
# log-softmax = z - logsumexp(z): the numerically safe way to get log-probabilities.
zt = torch.tensor(z3)
lse = torch.logsumexp(zt, 0)
print("logsumexp:", round(float(lse), 3))
print("by hand  z - lse:", [round(float(v), 3) for v in zt - lse])
print("log_softmax     :", [round(float(v), 3) for v in torch.log_softmax(zt, 0)])
zb = torch.tensor([1000.0, 999.0, 998.0])
print("logits near 1000, log_softmax:", [round(float(v), 3) for v in torch.log_softmax(zb, 0)], "(stable: the shift happens inside)")
zu = torch.tensor([0.0, -200.0])
print("a probability that underflows: log(softmax) =", float(torch.log(torch.softmax(zu, 0))[1]), "| log_softmax =", float(torch.log_softmax(zu, 0)[1]))
""")

# ---- 5.2 ----------------------------------------------------------------------------
n.md("## 5.2 Cross-entropy: punishing confident mistakes")
n.code("""
# Two wrong predictions for a River tile (class 8). float64 so the printed numbers are exact.
def make_p(river, sea, others):
    p = [others] * 10
    p[8], p[9] = river, sea
    return torch.tensor(p, dtype=torch.float64)

onehot = F.one_hot(torch.tensor(8), 10).double()
for name, p in (("A river 0.40, sea 0.52", make_p(0.40, 0.52, 0.01)),
                ("B river 0.01, sea 0.87", make_p(0.01, 0.87, 0.015)),
                ("C river 0.001, sea 0.879", make_p(0.001, 0.879, 0.015))):
    mse = F.mse_loss(p, onehot)
    ce = -torch.log(p[8])
    print(f"{name:26s} sum {float(p.sum()):.3f} | MSE {float(mse):.4f} | cross-entropy {float(ce):.3f}")
print("MSE can never exceed 0.2; cross-entropy keeps growing as p(true class) -> 0.")
""")
n.code("""
# The table of -ln p.
for p in (0.9, 0.5, 0.1, 0.01):
    print(f"p(true class) = {p:5.2f}  ->  loss {-math.log(p):.3f}")
""")
n.code("""
# Cross-entropy as a sum over the one-hot vector, then in one step from the logits.
ls = torch.log_softmax(zt, 0)
for t in (0, 2):
    oh = F.one_hot(torch.tensor(t), 3).float()
    print(f"target {t}: terms", [round(float(-oh[k] * ls[k]), 3) for k in range(3)],
          "| sum", round(float(-(oh * ls).sum()), 3),
          "| logsumexp - z[t] =", round(float(lse - zt[t]), 3),
          "| F.cross_entropy =", round(float(F.cross_entropy(zt[None], torch.tensor([t]))), 3))
""")
n.code("""
# A batch of three: the per-example losses, then mean (the default) and sum.
Z = torch.tensor([[2.0, 1.0, 0.1], [2.0, 1.0, 0.1], [0.0, 3.0, 0.0]])
T = torch.tensor([0, 2, 1])
per = F.cross_entropy(Z, T, reduction="none")
print("per example:", [round(float(v), 3) for v in per])
print("mean:", round(float(F.cross_entropy(Z, T)), 3), "| sum:", round(float(F.cross_entropy(Z, T, reduction="sum")), 3))
print("share of the sum from the one confident mistake:", round(100 * float(per[1] / per.sum()), 1), "%")
try:
    F.cross_entropy(Z, T.float())            # labels must be int64 class indices (Lesson 1.4)
except Exception as err:
    print("float labels are rejected:", type(err).__name__.replace("Error", " error"))
""")
n.code("""
# The gradient of cross-entropy w.r.t. the logits is  softmax(z) - onehot.
for t in (0, 2):
    zz = torch.tensor(z3, requires_grad=True)
    F.cross_entropy(zz[None], torch.tensor([t])).backward()
    hand = torch.softmax(torch.tensor(z3), 0) - F.one_hot(torch.tensor(t), 3)
    print(f"target {t}: autograd", [round(float(v), 3) for v in zz.grad], "| softmax - onehot", [round(float(v), 3) for v in hand])
""")
n.code("""
# Loss at init on real tiles: untrained linear model on the first 8 tiles of a seeded shuffle (the same idea as Lesson 6.2).
idx8 = torch.randperm(len(Y), generator=torch.Generator().manual_seed(0))[:8]
with torch.no_grad():
    zz = lin(X_u8[idx8].float().div(255).reshape(8, -1))
    per = F.cross_entropy(zz, Y[idx8], reduction="none")
print("per-tile loss:", [round(float(v), 3) for v in per])
print("mean:", round(float(per.mean()), 3), "| ln 10 =", round(math.log(10), 3), "(the loss of a model that knows nothing)")
""")

# ---- 5.3 ----------------------------------------------------------------------------
n.md("""
## 5.3 The double-softmax bug

`F.cross_entropy` expects raw logits and applies the softmax itself. Softmax once more by hand, "to be safe", and the loss still goes down. That is the dangerous part. We measure it.
""")
n.code("""
# The toy of the whole debugging chapter: 10 Gaussian clusters in 8 dimensions, 50 points each.
K, PER, D = 10, 50, 8
g = torch.Generator().manual_seed(0)
mu = torch.randn(K, D, generator=g) * 2
Xt = mu[torch.arange(K).repeat_interleave(PER)] + torch.randn(K * PER, D, generator=g) * 1.2
Yt = torch.arange(K).repeat_interleave(PER)
print(Xt.shape, Yt.shape)

def make_toy(seed=1):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(D, 16), nn.ReLU(), nn.Linear(16, K))
    with torch.no_grad():
        m[2].weight.mul_(0.1)      # small last layer: loss at init close to ln 10
        m[2].bias.zero_()
    return m

def train_toy(bug, x, y, steps, lr=0.5, seed=1):
    m = make_toy(seed)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    L = []
    for _ in range(steps):
        out = m(x)
        if bug:
            out = out.softmax(dim=1)         # THE BUG: softmax, then cross_entropy softmaxes again
        loss = F.cross_entropy(out, y)
        opt.zero_grad(); loss.backward(); opt.step()
        L.append(float(loss.detach()))
    with torch.no_grad():
        o = m(x)
        acc = float((o.argmax(1) == y).float().mean())
        conf = float(o.softmax(1).max(1).values.mean())
    return L, acc, conf
""")
n.code("""
Lok, acc_ok, conf_ok = train_toy(False, Xt, Yt, 100)
Lbug, acc_bug, conf_bug = train_toy(True, Xt, Yt, 100)
print("step   correct   double-softmax")
for s in range(0, 100, 10):
    print(f"{s:4d}   {Lok[s]:7.3f}   {Lbug[s]:7.3f}")
print(f"{99:4d}   {Lok[-1]:7.3f}   {Lbug[-1]:7.3f}")
print("accuracy  :", round(100 * acc_ok, 1), "% vs", round(100 * acc_bug, 1), "%   (the bug still learns something)")
print("confidence:", round(100 * conf_ok, 1), "% vs", round(100 * conf_bug, 1), "%")
print("loss ratio at step 100:", round(Lbug[-1] / Lok[-1], 1), "x")
""")
n.code("""
# Why: the second softmax squashes probabilities (all between 0 and 1) into a narrow band.
p = torch.softmax(torch.tensor([2.0, 1.0, 0.1]), 0)
q = torch.softmax(p, 0)
print("p (already probabilities):", [round(float(v), 3) for v in p])
print("softmax(p)               :", [round(float(v), 3) for v in q], "| the gap between the best and worst can never exceed 1 before exp")
# The best loss the bug can ever reach: a perfect prediction p = (1, 0, ..., 0) squashed once more.
for k in (3, 4, 10):
    q_best = math.e / (math.e + k - 1)
    print(f"{k:2d} classes: best possible q = {q_best:.3f} -> loss floor {-math.log(q_best):.3f}")
""")
n.code("""
# The gradient shrinks too: same logits, same target, the bug passes weaker gradients back.
for name, bug in (("correct", False), ("double softmax", True)):
    zz = torch.tensor([2.0, 1.0, 0.1], requires_grad=True)
    out = zz.softmax(0) if bug else zz
    F.cross_entropy(out[None], torch.tensor([0])).backward()
    print(f"{name:15s} loss {float(F.cross_entropy(out[None], torch.tensor([0])).detach()):.3f} | grad {[round(float(v), 3) for v in zz.grad]} | norm {float(zz.grad.norm()):.3f}")
""")
n.code("""
# Two checks that catch it: loss at init is fine (both near ln 10), but overfitting one batch of 20 points is not.
print("loss at init (correct, bug):", round(Lok[0], 3), round(Lbug[0], 3), "| ln 10 =", round(math.log(10), 3))
sel = torch.randperm(len(Yt), generator=torch.Generator().manual_seed(5))[:20]
Lo1, ao1, _ = train_toy(False, Xt[sel], Yt[sel], 300)
Lb1, ab1, _ = train_toy(True, Xt[sel], Yt[sel], 300)
print("overfit 20 points, 300 steps:")
print("  correct       last loss", round(Lo1[-1], 3), "| accuracy", round(100 * ao1), "%")
print("  double softmax last loss", round(Lb1[-1], 3), "| accuracy", round(100 * ab1), "%  <- never gets near 0")
""")
n.code("""
# The binary version of the same bug: BCE with logits vs BCE on probabilities that were already squashed.
logit, target = torch.tensor([3.0]), torch.tensor([1.0])
ok = F.binary_cross_entropy_with_logits(logit, target)
bug = F.binary_cross_entropy_with_logits(logit.sigmoid(), target)     # sigmoid applied twice
print("p =", round(float(logit.sigmoid()), 3), "| correct loss", round(float(ok), 3), "| double sigmoid loss", round(float(bug), 3), "|", round(float(bug / ok), 1), "x larger")
print("Rule: read the docs. cross_entropy and BCEWithLogits want logits; nll_loss and BCELoss want log-probs / probabilities.")
""")

# ---- 5.4 ----------------------------------------------------------------------------
n.md("## 5.4 Hidden layers and activations")
n.code("""
# Without an activation, two linear layers are ONE linear layer.
W1 = torch.tensor([[1.0, -1.0], [2.0, 0.0], [0.0, 1.0]]); b1 = torch.tensor([0.0, 1.0, -1.0])
W2 = torch.tensor([[1.0, 0.0, 2.0], [-1.0, 1.0, 1.0]]);   b2 = torch.tensor([0.5, -0.5])
x = torch.tensor([2.0, 1.0])
h = W1 @ x + b1
y = W2 @ h + b2
Wc, bc = W2 @ W1, W2 @ b1 + b2
print("two layers  h =", h.tolist(), "-> y =", y.tolist())
print("one layer   W =", Wc.tolist(), "b =", bc.tolist(), "-> y =", (Wc @ x + bc).tolist())
""")
n.code("""
# XOR-like data: four noisy clusters, classes on the diagonals. No single line separates them.
def clusters(seed, n=100):
    gg = torch.Generator().manual_seed(seed)
    centres = torch.tensor([[-1., -1.], [1., 1.], [-1., 1.], [1., -1.]])
    xs = torch.cat([c + 0.3 * torch.randn(n, 2, generator=gg) for c in centres])
    ys = torch.tensor([0] * n * 2 + [1] * n * 2)
    return xs, ys

Xtr, Ytr = clusters(10); Xte, Yte = clusters(11)

def fit(model, steps=300):
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(steps):
        loss = F.cross_entropy(model(Xtr), Ytr); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (round(float(F.cross_entropy(model(Xtr), Ytr)), 3),
                round(float((model(Xtr).argmax(1) == Ytr).float().mean()), 3),
                round(float((model(Xte).argmax(1) == Yte).float().mean()), 3))

torch.manual_seed(0); lin2 = nn.Linear(2, 2)
torch.manual_seed(0); mlp_x = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
print("linear : params", sum(p.numel() for p in lin2.parameters()), "(loss, train acc, test acc) =", fit(lin2))
print("1 hidden layer + ReLU: params", sum(p.numel() for p in mlp_x.parameters()), "(loss, train acc, test acc) =", fit(mlp_x))
""")
n.code("""
# The activation zoo at z = -2, 0, 2, with derivatives from autograd.
zs = torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)
for name, f in (("sigmoid", torch.sigmoid), ("tanh", torch.tanh), ("relu", torch.relu), ("gelu", F.gelu)):
    zs.grad = None
    out = f(zs)
    out.sum().backward()
    print(f"{name:8s} value {[round(float(v), 3) for v in out.detach()]} | derivative {[round(float(v), 3) for v in zs.grad]}")
""")
n.code("""
# Why sigmoid is hard to stack: its derivative is at most 0.25, and the factors multiply layer by layer.
for z in (0.0, 2.0, 5.0, 10.0):
    s = torch.sigmoid(torch.tensor(z))
    print(f"sigmoid'({z:4.1f}) = {float(s * (1 - s)):.2e}")
print("best case through 10 sigmoid layers: 0.25 ** 10 =", 0.25 ** 10)
print("ReLU, active unit: 1 ** 10 =", 1.0 ** 10)
""")
n.code("""
# A dead ReLU: negative input, zero output, zero slope, nothing to learn from.
zd = torch.tensor([-3.0], requires_grad=True)
torch.relu(zd).backward()
print("input -3 -> output", float(torch.relu(zd).detach()), "| gradient", float(zd.grad))
""")
n.code("""
# One forward pass through the EuroSAT MLP, shapes at every step. 8 tiles from a seeded shuffle.
idx = torch.randperm(len(Y), generator=torch.Generator().manual_seed(0))[:8]
xb = X_u8[idx].float() / 255
torch.manual_seed(0)
m2 = nn.Sequential(nn.Flatten(), nn.Linear(12288, 256), nn.ReLU(), nn.Linear(256, 10))
with torch.no_grad():
    a = m2[0](xb); pre = m2[1](a); post = m2[2](pre); out = m2[3](post)
print("input", tuple(xb.shape), "-> flatten", tuple(a.shape), "-> Linear", tuple(pre.shape), "-> ReLU", tuple(post.shape), "-> Linear", tuple(out.shape))
print("layer 1:", 12288 * 256 + 256, "| layer 2:", 256 * 10 + 10, "| total:", sum(p.numel() for p in m2.parameters()))
print("ReLU outputs exactly 0 per tile:", (post == 0).sum(1).tolist(), "of 256")
""")

# ---- 5.5 ----------------------------------------------------------------------------
n.md("## 5.5 Count MLP parameters by hand")
n.code("""
# The rule: a Linear(in, out) layer has in * out weights + out biases.
def mlp_from(widths):
    layers = []
    for k in range(len(widths) - 1):
        layers.append(nn.Linear(widths[k], widths[k + 1]))
        if k < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)

toy = mlp_from([5, 4, 2])
print("toy 5-4-2 by hand: (5*4 + 4) + (4*2 + 2) =", 5 * 4 + 4, "+", 4 * 2 + 2, "=", 24 + 10)
print("toy 5-4-2 numel  :", sum(p.numel() for p in toy.parameters()))
""")
n.code("""
def by_hand(widths):
    return [widths[k] * widths[k + 1] + widths[k + 1] for k in range(len(widths) - 1)]

for name, w in (("A", [12288, 1024, 10]), ("B", [12288, 64, 64, 64, 10]), ("C", [12288, 32, 256, 10])):
    torch.manual_seed(0)
    m = mlp_from(w)
    layers = by_hand(w)
    counted = sum(p.numel() for p in m.parameters())
    print(f"{name} {w}")
    print("   per layer by hand:", layers, "| total by hand:", sum(layers), "| sum(p.numel()):", counted, "| match:", sum(layers) == counted)
""")
n.code("""
# Where do the parameters sit? Almost all in the first layer: every hidden unit looks at all 12,288 numbers.
w = [12288, 1024, 10]
print("cost of ONE first-layer unit:", 12288 + 1, "(12,288 weights + 1 bias)")
print("model A: first layer share =", round(100 * by_hand(w)[0] / sum(by_hand(w)), 1), "%")
print("model A vs model C:", round(sum(by_hand([12288, 1024, 10])) / sum(by_hand([12288, 32, 256, 10])), 1), "x more parameters")
print("the Chapter 3 recap model 12288-256-10:", sum(by_hand([12288, 256, 10])))
""")
n.code("""
# Memory: float32 weights are 4 bytes each. AdamW also keeps 2 extra copies and gradients are 1 more: 16 bytes per parameter.
for name, w in (("A", [12288, 1024, 10]), ("C", [12288, 32, 256, 10])):
    P = sum(by_hand(w))
    print(f"{name}: weights {4 * P / 1e6:.1f} MB | weights + grads + AdamW state {16 * P / 1e6:.1f} MB")
# Check on a real optimizer: one AdamW step creates exactly two extra tensors per weight.
torch.manual_seed(0)
mA = mlp_from([12288, 64, 10])
opt = torch.optim.AdamW(mA.parameters(), lr=1e-3)
mA(torch.randn(8, 12288)).sum().backward()
opt.step()
extra = sum(v.numel() for s in opt.state.values() for k, v in s.items() if k in ("exp_avg", "exp_avg_sq"))
print("AdamW extra numbers / parameters:", extra / sum(p.numel() for p in mA.parameters()))
""")

# ---- 5.6 ----------------------------------------------------------------------------
n.md("""
## 5.6 MLP live: EuroSAT with one hidden layer

CPU-sized: one hidden layer of 256 units (3.1 million parameters), 10 epochs, the full 21,600-tile training split from Chapter 4 (80/10/10, stratified, seed 0), train-only normalisation. This is one run with one seed.
""")
n.code("""
from torchwheel import Trainer, TrainConfig, seed_everything
from torchwheel.models import MLP, count_params
from torchwheel.data import TensorBatches, channel_stats

sp = stratified_split(Y)                # 80/10/10 per class, seed 0: the split of Chapter 4
tr, va, te = (torch.tensor(sp[k]) for k in ("train", "val", "test"))
mean, std = channel_stats(X_u8[tr])        # train tiles only
print("split:", len(tr), len(va), len(te), "| train mean", [round(float(v), 4) for v in mean], "std", [round(float(v), 4) for v in std])
val_ld = TensorBatches(X_u8[va], Y[va], mean, std, batch_size=512)
test_ld = TensorBatches(X_u8[te], Y[te], mean, std, batch_size=512)

def train_mlp(seed, epochs=10):
    ld = TensorBatches(X_u8[tr], Y[tr], mean, std, batch_size=256, shuffle=True, seed=seed)
    cfg = TrainConfig(name=f"rung2_mlp_s{seed}", epochs=epochs, opt="adamw", lr=1e-3, seed=seed)
    seed_everything(seed)                               # seed first, then build the model
    tr_ = Trainer(MLP(hidden=(256,)), cfg, device="cpu")
    res = tr_.fit(ld, val_ld)
    return tr_, res
print("parameters:", count_params(MLP(hidden=(256,))), "= 3,145,984 + 2,570")
""")
n.code("""
trainer, res = train_mlp(0)
for h in res["history"]:
    print(f"epoch {h['epoch']:2d}  train loss {h['train_loss']:.3f}  val loss {h['val_loss']:.3f}  val acc {100 * h['val_acc']:.1f} %")
test = trainer.evaluate(test_ld)
print("test accuracy (touched once):", round(100 * test["acc"], 1), "% | one seed; your numbers will differ a little")
""")
n.code("""
# Loss at init and the shapes: the checks of Chapter 6, applied to this model.
seed_everything(0)
fresh = MLP(hidden=(256,))
xb, yb = next(iter(val_ld))
with torch.no_grad():
    out = fresh(xb)
print("batch", tuple(xb.shape), "-> logits", tuple(out.shape), "| loss at init", round(float(F.cross_entropy(out, yb)), 3), "| ln 10 =", round(math.log(10), 3))
""")

# ---- 5.7 ----------------------------------------------------------------------------
n.md("""
## 5.7 Rung 2: MLP with 3 seeds and a confidence interval

CPU-sized version of the experiment: 3 seeds, 10 epochs, one hidden layer of 256. The full run (the real ladder configuration, more epochs, the complete table with all rungs) is in the experiment lesson. With only 3 seeds the interval is wide; that is the honest message.
""")
n.code("""
from torchwheel import mean_ci

accs = [test["acc"]]                      # seed 0 is the run from 5.6, not repeated
print("seed 0 test acc", round(100 * accs[0], 2), "% (from 5.6)")
for seed in (1, 2):
    tr_, _ = train_mlp(seed)
    accs.append(tr_.evaluate(test_ld)["acc"])
    print("seed", seed, "test acc", round(100 * accs[-1], 2), "%")
ci = mean_ci(accs)
print(f"mean {100 * ci['mean']:.2f} %  95% CI +/- {100 * ci['half']:.2f}  [{100 * ci['lo']:.2f}, {100 * ci['hi']:.2f}]  (n = {ci['n']}, t-interval)")
print("spread (max - min):", round(100 * (max(accs) - min(accs)), 2), "points")
""")
n.md("""
Read it like this: a gain smaller than the spread between seeds is not a result. Rung 1 (logistic regression, Chapter 4) was one seed; to compare rungs fairly, both need the same seeds and an interval.
""")

out = Path(__file__).resolve().parent.parent / "ch05" / "ch05.ipynb"
n.save(out)
print("wrote", out, len(n.cells), "cells")
