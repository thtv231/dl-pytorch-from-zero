"""Source of repo/ch06/ch06.ipynb — Chapter 6: Debugging (checklist as code, loss at init, overfit one batch, gradients, curves, gallery). Build: py -3.12 repo/_src/ch06.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md("""
# Chapter 6: Debugging — the checklist as runnable checks

A training run that does not learn rarely says why. This chapter turns the debugging checklist into small functions you can run on any model: data check, loss at init, overfit one batch, gradient and parameter checks, learning-rate sweep, honest evaluation. Then we read loss curves, log gradient and activation statistics, and finish with a gallery of eight broken runs, each followed by the check that finds the bug.

The toy is the one from the theory videos: 10 Gaussian clusters in 8 dimensions, 50 points each. It is made up, tiny, and runs in seconds.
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
import matplotlib.pyplot as plt

torch.set_num_threads(1)
print("torch", torch.__version__)
LN10 = math.log(10)

# The toy: 10 clusters, 8 features. 500 training points and 200 validation points from the same clusters.
K, PER, D = 10, 50, 8
g = torch.Generator().manual_seed(0)
mu = torch.randn(K, D, generator=g) * 2
Y = torch.arange(K).repeat_interleave(PER)
X = mu[Y] + torch.randn(K * PER, D, generator=g) * 1.2
Yv = torch.arange(K).repeat_interleave(20)
Xv = mu[Yv] + torch.randn(K * 20, D, generator=g) * 1.2
# A fixed batch of 20 training points, used for the overfit and gradient checks.
idx = torch.randperm(500, generator=torch.Generator().manual_seed(5))[:20]
xb, yb = X[idx], Y[idx]
print(X.shape, Y.shape, Xv.shape, "| batch of 20 covers", len(set(yb.tolist())), "classes")
""")
n.code("""
class Net(nn.Module):
    # 8 -> H -> H -> 10. With unreg=True the middle layer sits in a plain Python list, so PyTorch cannot see it (bug 4).
    def __init__(self, H=16, unreg=False, drop=0.0):
        super().__init__()
        self.a = nn.Linear(D, H)
        mid = nn.Linear(H, H)
        if unreg:
            self.mid = [mid]
        else:
            self.mid_ = mid                  # registered as a submodule
            self.mid = [mid]
        self.c = nn.Linear(H, K)
        self.drop = nn.Dropout(drop)
        with torch.no_grad():
            self.c.weight.mul_(0.1)          # small last layer: loss at init is close to ln 10
            self.c.bias.zero_()
        self.unreg = unreg

    def forward(self, x):
        x = self.drop(F.relu(self.a(x)))
        x = self.drop(F.relu(self.mid[0](x)))
        return self.c(x)

def make(seed=1, **kw):
    torch.manual_seed(seed)
    return Net(**kw)

n_params = lambda params: sum(p.numel() for p in params)
print("parameters by hand: (8*16+16) + (16*16+16) + (16*10+10) =", 144, "+", 272, "+", 170, "=", 144 + 272 + 170)
print("sum(p.numel()):", n_params(make().parameters()))
""")

# ---- 6.1 ----------------------------------------------------------------------------
n.md("""
## 6.1 The checklist: walk the wheel

Six checks, in order. Each is a function with a clear pass or fail. First the symptom they are for: a run whose loss sits at 2.3 for 20 epochs.
""")
n.code("""
def fit_epochs(m, opt, epochs=20, bs=50, seed=3):
    gen = torch.Generator().manual_seed(seed)
    ep, accs = [], []
    for _ in range(epochs):
        perm = torch.randperm(500, generator=gen)
        ls = []
        for i in range(0, 500, bs):
            ii = perm[i:i + bs]
            loss = F.cross_entropy(m(X[ii]), Y[ii])
            opt.zero_grad(); loss.backward(); opt.step()
            ls.append(float(loss.detach()))
        ep.append(sum(ls) / len(ls))
        m.eval()
        with torch.no_grad():
            accs.append(float((m(X).argmax(1) == Y).float().mean()))
        m.train()
    return ep, accs

m = make(1)
stale = make(1)                               # a leftover copy of the model from an earlier cell
opt = torch.optim.SGD(stale.parameters(), lr=0.5)   # the optimizer holds the WRONG model
w0 = m.a.weight.detach().clone()
ep, accs = fit_epochs(m, opt)
print("epoch losses:", [round(v, 3) for v in ep[:6]], "...", round(ep[-1], 3))
print("train accuracy after 20 epochs:", round(100 * accs[-1], 1), "% (chance is 10 %)")
print("largest weight change:", float((m.a.weight.detach() - w0).abs().max()))
""")
n.md("**Check 1: the data.** Shapes, dtypes, label range, class counts, NaN.")
n.code("""
def check_data(x, y, n_classes=10):
    problems = []
    if x.dtype != torch.float32: problems.append(f"x dtype {x.dtype}")
    if y.dtype != torch.int64: problems.append(f"y dtype {y.dtype}")
    if y.min() < 0 or y.max() >= n_classes: problems.append("label out of range")
    if torch.isnan(x).any(): problems.append("NaN in x")
    counts = torch.bincount(y, minlength=n_classes).tolist()
    print("x", tuple(x.shape), x.dtype, "| y", tuple(y.shape), y.dtype, "| labels", int(y.min()), "to", int(y.max()))
    print("x min/max/mean/std:", round(float(x.min()), 2), round(float(x.max()), 2), round(float(x.mean()), 2), round(float(x.std()), 2))
    print("class counts (whole set):", counts)
    print("problems:", problems or "none")
    return problems

b = torch.randperm(500, generator=torch.Generator().manual_seed(3))[:50]
_ = check_data(X[b], Y[b])
""")
n.md("**Check 2: loss at init.** A classifier that knows nothing should score about ln C.")
n.code("""
def check_init(model, x, y, c=10, tol=0.1):
    model.eval()
    with torch.no_grad():
        loss = float(F.cross_entropy(model(x), y))
    ok = abs(loss - math.log(c)) < tol
    print(f"loss at init {loss:.3f} | ln {c} = {math.log(c):.3f} | {'PASS' if ok else 'FAIL'}")
    return ok

check_init(make(1), X, Y)
""")
n.md("**Check 3: overfit one batch.** 20 points, 200 steps. A healthy model must reach almost zero. Here the same check run on the broken wiring (optimizer on the wrong model) and on the right one.")
n.code("""
def train_run(bug, x, y, steps, lr=0.5, seed=1):
    # One short full-batch run with one named bug planted (bug="none" is the healthy run).
    lr = 20.0 if bug == "lr_high" else lr
    if bug == "shuffled":
        y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(9))]
    m = make(seed, unreg=(bug == "unreg"), H=32 if bug == "no_eval" else 16, drop=0.3 if bug == "no_eval" else 0.0)
    other = make(seed)
    opt_params = list(other.parameters()) if bug == "wrong_opt" else list(m.parameters())
    opt = torch.optim.SGD(opt_params, lr=lr)
    before = [p.detach().clone() for p in m.parameters()]
    L, gtot, gl, moved = [], [], None, None
    for s in range(steps):
        out = m(x)
        if bug == "double_softmax":
            out = out.softmax(dim=1)
        loss = F.cross_entropy(out, y)
        if bug != "zero_grad" or s == 0:
            opt.zero_grad()
        loss.backward()
        ps = [p for p in m.parameters() if p.grad is not None]
        gtot.append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in ps))) if ps else 0.0)
        if s == 0:
            gl = [float(p.grad.norm()) if p.grad is not None else 0.0 for p in m.parameters()]
        L.append(float(loss.detach()))
        opt.step()
        if s == 0:
            moved = max(float((p.detach() - b).abs().max()) for p, b in zip(m.parameters(), before))
    own = {id(p) for p in opt_params}
    rep = {"grad_layers": gl, "gtot1": gtot[0], "gtot3": gtot[2] if steps > 2 else gtot[-1], "moved1": moved,
           "n_model": n_params(m.parameters()), "n_opt_own": n_params([p for p in m.parameters() if id(p) in own])}
    return m, L, rep

def check_overfit(bug, steps=200):
    _, L, _ = train_run(bug, xb, yb, steps)
    ok = L[-1] < 0.05
    print(f"{bug:15s} first {L[0]:.3f} -> last {L[-1]:.3f} | {'PASS' if ok else 'FAIL'}")
    return ok

check_overfit("none"); check_overfit("wrong_opt")
""")
n.md("**Check 4: gradients and parameters.** Is every parameter in the optimizer, does it get a gradient, does a step move it?")
n.code("""
def check_grads(bug):
    _, L, r = train_run(bug, xb, yb, 200)
    expect = 586 if bug != "no_eval" else 32 * 8 + 32 + 32 * 32 + 32 + 32 * 10 + 10
    ratio = r["gtot3"] / r["gtot1"] if r["gtot1"] > 0 else float("nan")
    flags = []
    if any(v == 0.0 or not math.isfinite(v) for v in r["grad_layers"]): flags.append("a layer has zero/NaN gradient")
    if not math.isfinite(ratio) or ratio > 2: flags.append(f"grad norm grows (step 3 / step 1 = {ratio:.2f})")
    if r["moved1"] == 0.0: flags.append("no parameter moved after step 1")
    if r["n_opt_own"] != expect or r["n_model"] != expect: flags.append(f"optimizer owns {r['n_opt_own']} of {r['n_model']} (expected {expect})")
    print(f"{bug:15s} layer grad norms {[round(v, 3) for v in r['grad_layers']]}")
    print(f"{'':15s} moved {r['moved1']:.3f} | params in model/optimizer {r['n_model']}/{r['n_opt_own']} | flags: {flags or 'none'}")
    return bool(flags)

check_grads("none"); check_grads("wrong_opt")
""")
n.md("**Check 5: learning-rate sweep.** 30 full-batch steps at five learning rates on the healthy model. Look for the range where the loss clearly falls.")
n.code("""
print("lr        first    last")
for lr in (0.005, 0.05, 0.5, 5.0, 50.0):
    _, Ls, _ = train_run("none", X, Y, 30, lr=lr)
    last = Ls[-1] if math.isfinite(Ls[-1]) else float("nan")
    print(f"{lr:6}  {Ls[0]:7.3f}  {last:8.3f}")
print("too small: barely moves | good: falls | too big: stays at 2.3, jumps up or becomes nan")
""")
n.md("**Check 6: honest evaluation.** Train accuracy and validation accuracy on points the model never saw; and the model must be in `eval()` mode.")
n.code("""
def acc(m, x, y, keep_mode=False):
    if not keep_mode:
        m.eval()
    with torch.no_grad():
        return float((m(x).argmax(1) == y).float().mean())

mt, _, _ = train_run("none", X, Y, 200)
print("healthy: train acc", round(100 * acc(mt, X, Y), 1), "% | val acc", round(100 * acc(mt, Xv, Yv), 1), "%")

# Forgotten eval(): dropout stays active, so the same weights and the same points give different scores each call.
torch.manual_seed(1)
md = Net(H=32, drop=0.3)
od = torch.optim.SGD(md.parameters(), lr=0.5)
md.train()
for _ in range(200):
    ld = F.cross_entropy(md(X), Y)
    od.zero_grad(); ld.backward(); od.step()
with torch.no_grad():
    a1, a2 = [float(F.cross_entropy(md(Xv), Yv)) for _ in range(2)]       # still in train mode
md.eval()
with torch.no_grad():
    e1, e2 = [float(F.cross_entropy(md(Xv), Yv)) for _ in range(2)]
print("train mode, two calls, val loss:", round(a1, 3), round(a2, 3), "<- different")
print("eval mode,  two calls, val loss:", round(e1, 3), round(e2, 3), "<- identical")
""")
n.code("""
# Loud bugs are the cheap ones: a wrong label dtype stops the run at once.
lg = make(1)(X[:8])
for name, bad in (("float32", Y[:8].float()), ("int32", Y[:8].int())):
    try:
        F.cross_entropy(lg, bad)
        print(name, "labels: no error")
    except Exception as err:
        print(name, "labels are rejected:", type(err).__name__.replace("Error", " error"))
print("Quiet bugs (the rest of this chapter) only show up in the checks above.")
""")

# ---- 6.2 ----------------------------------------------------------------------------
n.md("""
## 6.2 Loss at init: what number to expect

For C classes and a model that knows nothing, every class gets probability 1/C and the loss is -ln(1/C) = ln C: 0.693 for two classes, 2.303 for ten, 6.908 for a thousand.
""")
n.code("""
# Hook: three fresh models, same code path, three different first losses.
idx7 = torch.randperm(500, generator=torch.Generator().manual_seed(7))[:50]
xb7, yb7 = X[idx7], Y[idx7]

def net(c=10, seed=0, last=1.0):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, c))
    with torch.no_grad():
        m[4].weight.mul_(last); m[4].bias.mul_(last)
    return m

L = lambda m, x, y: float(F.cross_entropy(m(x), y).detach())
print("A  normal 10-class model          :", round(L(net(), xb7, yb7), 3), "| ln 10   =", round(LN10, 3))
print("B  head with 1000 outputs by mistake:", round(L(net(1000), xb7, yb7), 3), "| ln 1000 =", round(math.log(1000), 3))
print("C  inputs left on a 0-255 scale     :", round(L(net(), 128 + 40 * xb7, yb7), 3), "| far above ln 10")
""")
n.code("""
# ln C, measured: random data, five seeds each. Equal logits would give exactly ln C.
print("   C   ln C   uniform logits   measured (5 seeds)  min..max")
for c in (2, 10, 100, 1000):
    uni = float(F.cross_entropy(torch.zeros(1, c), torch.tensor([0])))
    ms = []
    for s in range(5):
        torch.manual_seed(100 + s)
        x = torch.randn(2000, 8); y = torch.randint(0, c, (2000,))
        ms.append(L(net(c, s), x, y))
    print(f"{c:5d}  {math.log(c):.3f}   {uni:.3f}           {sum(ms) / 5:.3f}              {min(ms):.3f}..{max(ms):.3f}")
bce = float(F.binary_cross_entropy_with_logits(torch.zeros(4), torch.ones(4)))
print("binary cross-entropy with logits at 0:", round(bce, 3), "= ln 2 =", round(math.log(2), 3))
""")
n.code("""
# Logit scale: the bigger the random logits, the further the init loss sits above ln 10.
gg = torch.Generator().manual_seed(1)
print("logit std   loss at init   smallest p   largest p")
for s in (0.1, 1, 3, 10):
    z = s * torch.randn(20000, 10, generator=gg)
    y = torch.randint(0, 10, (20000,), generator=gg)
    p = z.softmax(1)
    print(f"{s:8}   {float(F.cross_entropy(z, y)):10.3f}   {float(p.min()):10.2e}   {float(p.max()):.3f}")
""")
n.code("""
# Unbalanced classes: the best "know nothing but the class shares" loss is the entropy of the shares, below ln C.
p = torch.tensor([0.7, 0.2, 0.1])
H = float(-(p * p.log()).sum())
print("shares", [round(float(v), 2) for v in p], "| entropy", round(H, 3), "| ln 3 =", round(math.log(3), 3))
bias = p.log()
print("set the last-layer bias to log(share):", [round(float(v), 3) for v in bias])
z = bias.expand(10000, 3)
y = torch.multinomial(p, 10000, replacement=True, generator=torch.Generator().manual_seed(0))
print("loss with that bias, no input at all:", round(float(F.cross_entropy(z, y)), 3), "(about the entropy)")
""")
n.md("Now on EuroSAT. The loss at init depends on the input scale, which is why the pipeline of Chapter 4 normalises with train-only statistics.")
n.code("""
import numpy as np
from PIL import Image
from torchwheel.models import MLP

# EuroSAT (Zenodo record 7711810, MIT licence, 94.7 MB): EuroSAT_RGB.zip unzips to a folder EuroSAT_RGB with the 10 class folders.
# On your own machine: download it from https://zenodo.org/records/7711810 and set DATA_DIR (or the EUROSAT_DIR variable).
# On Colab the next lines download and unzip it for you.
NB_DIR = Path("/content/repo/ch06") if ON_COLAB else Path.cwd()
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
CACHE = DATA_DIR.parent / "eurosat_u8.pt"      # same cache file as Chapters 4 and 5
print("data found:", DATA_DIR.is_dir())
classes = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
files = [f"{c}/{f}" for c in classes for f in sorted(os.listdir(DATA_DIR / c)) if f.endswith(".jpg")]

from torchwheel.data import load_eurosat

X_u8, Y_e = load_eurosat(DATA_DIR, cache=CACHE)

# The lessons' EuroSAT probes read the first 6 tiles of each class (string order of the file names): 60 tiles.
starts = [int((Y_e < k).sum()) for k in range(10)]
sel60 = torch.cat([torch.arange(st, st + 6) for st in starts])
tx, ty = X_u8[sel60].float(), Y_e[sel60]              # values 0..255
tm, ts = tx.mean((0, 2, 3), keepdim=True), tx.std((0, 2, 3), keepdim=True)
print("tiles", tuple(X_u8.shape), "| probe tiles", tuple(tx.shape), "| pixel range", int(tx.min()), int(tx.max()))
""")
n.code("""
def tile_net(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Flatten(), nn.Linear(12288, 64), nn.ReLU(), nn.Linear(64, 10))

def tile_loss(xx):
    r = [L(tile_net(s_), xx, ty) for s_ in range(5)]
    return sum(r) / 5, min(r), max(r)

print("12288-64-10 MLP, 60 tiles, mean of 5 seeds (min..max):")
for name, xx in {"raw 0-255": tx, "divided by 255": tx / 255, "normalised (mean/std of these tiles)": (tx - tm) / ts}.items():
    m_, lo, hi = tile_loss(xx)
    print(f"  {name:38s} loss at init {m_:7.3f}  ({lo:.3f}..{hi:.3f}) | ln 10 = {LN10:.3f}")
""")

# ---- 6.3 ----------------------------------------------------------------------------
n.md("""
## 6.3 Overfit one batch

Take 20 points and train on them alone. A model with 586 parameters has more than enough room to memorise 20 labels, so the loss must go to almost zero. If it cannot, the bug is in the code, not in the data or the model size.
""")
n.code("""
print("capacity: 586 parameters for 20 points =", round(586 / 20, 1), "parameters per point")
L_ok, A_ok = [], []
m = make(1)
opt = torch.optim.SGD(m.parameters(), lr=0.5)
for _ in range(200):
    out = m(xb)
    loss = F.cross_entropy(out, yb)
    opt.zero_grad(); loss.backward(); opt.step()
    L_ok.append(loss.item()); A_ok.append(float((out.argmax(1) == yb).float().mean()))
print("steps 0,10,...,190 :", [round(v, 3) for v in L_ok[::10]], "... last", round(L_ok[-1], 4))
print("first step below 0.01:", next(i for i, v in enumerate(L_ok) if v < 0.01), "| first step with 100 % accuracy:", next(i for i, v in enumerate(A_ok) if v == 1.0))
""")
n.code("""
# Variants of the overfit run: what each change does to the curve.
def overfit(bug="ok", lr=0.5, steps=200, drop=0.0, noise=0.0, y=yb, x=xb):
    m = make(1, drop=drop)
    other = make(1)
    opt = torch.optim.SGD((other if bug == "wrong" else m).parameters(), lr=lr)
    L, A = [], []
    for _ in range(steps):
        xx = x + noise * torch.randn_like(x) if noise else x
        out = m(xx)
        if bug == "dsm":
            out = out.softmax(1)
        l = F.cross_entropy(out, y)
        opt.zero_grad(); l.backward()
        L.append(l.item()); A.append(float((out.argmax(1) == y).float().mean()))
        opt.step()
    return L, A

torch.manual_seed(0)
rows = {"healthy": overfit(), "dropout 0.3 left on": overfit(drop=0.3), "input noise 0.5": overfit(noise=0.5),
        "lr 0.001 (too small)": overfit(lr=0.001), "double softmax": overfit("dsm"), "optimizer on wrong model": overfit("wrong")}
print(f"{'run':28s} first    last   min(last 50)  accuracy at end")
for k, (Ls, As) in rows.items():
    print(f"{k:28s} {Ls[0]:.3f}  {Ls[-1]:.3f}  {min(Ls[-50:]):.3f}        {100 * As[-1]:.0f} %")
""")
n.code("""
# The blind spot: shuffled labels are overfit just as easily. The check proves the code can learn, not that the labels are right.
perm = torch.randperm(len(yb), generator=torch.Generator().manual_seed(9))
Ls, As = overfit(y=yb[perm])
print("shuffled labels, same batch: last loss", round(Ls[-1], 4), "| accuracy", round(100 * As[-1]), "%")
print("labels that actually changed:", int((yb[perm] != yb).sum()), "of 20")
ms, _, _ = train_run("shuffled", X, Y, 200)
print("train on the whole shuffled set -> val accuracy:", round(100 * acc(ms, Xv, Yv), 1), "% (chance is 10 %): that is what exposes it (check 6)")
""")
n.md("The same check on EuroSAT: 20 tiles, 2 per class, the 12288-256-10 MLP (3.1 million parameters).")
n.code("""
first2 = torch.cat([torch.arange(st, st + 2) for st in starts])         # first 2 tiles of each class
xe = (X_u8[first2].float() - tm.round(decimals=1)) / ts.round(decimals=1)   # 60-tile mean/std from 6.2, as printed (1 decimal)
ye = Y_e[first2]
torch.manual_seed(0)
me = nn.Sequential(nn.Flatten(), nn.Linear(12288, 256), nn.ReLU(), nn.Linear(256, 10))
oe = torch.optim.SGD(me.parameters(), lr=0.01, momentum=0.9)
Le, Ae = [], []
for _ in range(150):
    out = me(xe)
    loss = F.cross_entropy(out, ye)
    oe.zero_grad(); loss.backward()
    Le.append(loss.item()); Ae.append((out.argmax(1) == ye).float().mean().item())
    oe.step()
first_below_ = next(i for i, v in enumerate(Le) if v < 0.01)
print("tiles:", len(ye), "| parameters:", n_params(me.parameters()), "| ratio:", n_params(me.parameters()) // 20, "parameters per tile")
print("loss: first", round(Le[0], 3), "| step 10", round(Le[10], 3), "| first step below 0.01:", first_below_, "| loss there", round(Le[first_below_], 3), "| last", round(Le[-1], 4))
print("first step with 100 % accuracy:", next(i for i, v in enumerate(Ae) if v == 1.0))
""")

# ---- 6.4 ----------------------------------------------------------------------------
n.md("""
## 6.4 Gradient norms, dead ReLUs, exploding gradients

A gradient norm is one number per layer that says how hard each layer is being pushed. First by hand on a two-layer network, then three runs that fail in three different ways.
""")
n.code("""
# By hand: x = [1, 2], W1 = [[0.5, 0.5], [1, -0.25]], w2 = [1, 2], target 1, loss = 0.5 * (y - t)^2.
x = torch.tensor([1.0, 2.0])
W1 = torch.tensor([[0.5, 0.5], [1.0, -0.25]], requires_grad=True)
w2 = torch.tensor([1.0, 2.0], requires_grad=True)
z = W1 @ x; h = torch.relu(z); y = (w2 * h).sum()
loss = 0.5 * (y - 1.0) ** 2
loss.backward()
print("z", z.tolist(), "| y", float(y.detach()), "| loss", float(loss.detach()))
print("grad w2:", w2.grad.tolist(), "| norm", round(float(w2.grad.norm()), 3), "(sqrt 5.625)")
print("grad W1:", W1.grad.tolist(), "| norm", float(W1.grad.norm()), "(sqrt 56.25)")
tot = math.sqrt(float(w2.grad.norm()) ** 2 + float(W1.grad.norm()) ** 2)
print("total gradient norm:", round(tot, 3), "(sqrt 61.875)")
print("update/weight ratio at lr 0.01:", round(0.01 * float(W1.grad.norm()) / float(W1.detach().norm()), 4), "for W1 | rule of thumb: about 0.001 to 0.01")
""")
n.code("""
ACTS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}

def mlp(depth, act="relu", s=1.0, H=16, seed=1):
    torch.manual_seed(seed)
    layers, d = [], D
    for _ in range(depth):
        layers += [nn.Linear(d, H), ACTS[act]()]
        d = H
    layers.append(nn.Linear(H, K))
    m = nn.Sequential(*layers)
    for l in m:
        if isinstance(l, nn.Linear):
            nn.init.normal_(l.weight, 0, s * math.sqrt(2.0 / l.in_features))
            nn.init.zeros_(l.bias)
    with torch.no_grad():
        m[-1].weight.mul_(0.1)
    return m

lin = lambda m: [l for l in m if isinstance(l, nn.Linear)]

def layer_norms(m):
    m.zero_grad()
    F.cross_entropy(m(xb), yb).backward()
    return [(l.weight.grad.norm().item(), l.weight.norm().item()) for l in lin(m)]

def dead_fraction(m):
    # per ReLU layer: share of units that are exactly 0 for every one of the 20 inputs
    res, h = [], xb
    for l in m:
        h = l(h)
        if isinstance(l, nn.ReLU):
            res.append(((h > 0).sum(0) == 0).float().mean().item())
    return res

def run_net(m, lr, steps=100, clip=None, track_dead=False):
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    Ls, G1, DD = [], [], []
    for _ in range(steps):
        loss = F.cross_entropy(m(xb), yb)
        opt.zero_grad(); loss.backward()
        G1.append(lin(m)[0].weight.grad.norm().item())
        if clip:
            torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
        Ls.append(loss.item())
        if track_dead:
            DD.append(dead_fraction(m))
        opt.step()
    acc_ = (m(xb).argmax(1) == yb).float().mean().item()
    return Ls, G1, acc_, DD

# Three runs with the same first loss (about 2.3): healthy, vanishing, exploding.
LH, GH, aH, _ = run_net(mlp(3), 0.1)
LV, GV, aV, _ = run_net(mlp(10, "sigmoid"), 0.1)
LE, GE, aE, _ = run_net(mlp(3), 5.0)
print("first losses :", [round(v[0], 3) for v in (LH, LV, LE)])
print("healthy  (ReLU, 3 hidden, lr 0.1)   : losses", [round(v, 3) for v in LH[:5]], "-> last", round(LH[-1], 3), "| acc", round(aH, 2))
print("vanishing(sigmoid, 10 hidden, lr 0.1): losses", [round(v, 3) for v in LV[:5]], "-> last", round(LV[-1], 3), "| acc", round(aV, 2))
print("exploding(ReLU, 3 hidden, lr 5.0)   : losses", [f"{v:.3g}" for v in LE[:7]])
print("first-layer grad norm at step 0:", [float(f"{v[0]:.3g}") for v in (GH, GV, GE)], "<- the vanishing run starts ~100000x weaker")
print("explode run is NaN from step", next(i for i, v in enumerate(LE) if not math.isfinite(v)))
""")
n.code("""
# Vanishing: sigmoid' is at most 0.25, and the chain rule multiplies one factor per layer.
print("0.25 ** 10 =", 0.25 ** 10)
nS, nR = layer_norms(mlp(10, "sigmoid")), layer_norms(mlp(10, "relu"))
print("sigmoid, 10 layers, grad norm layer 1 .. 10 :", [float(f"{a:.2g}") for a, _ in nS])
print("ReLU,    10 layers, grad norm layer 1 .. 10 :", [float(f"{a:.2g}") for a, _ in nR])
print("update / weight ratio of layer 1 (lr 0.1): healthy", round(0.1 * layer_norms(mlp(3))[0][0] / layer_norms(mlp(3))[0][1], 4),
      "| sigmoid-10", f"{0.1 * nS[0][0] / nS[0][1]:.1e}")
""")
n.code("""
# Dead ReLUs by hand: one unit, three inputs, upstream signal 2. One large step pushes the unit below zero for every input.
xs3 = torch.tensor([[1.0, 2.0], [2.0, 1.0], [0.5, 1.0]])
w_, b_ = torch.tensor([0.4, 0.3]), 0.1
print("z before :", [round(float(v), 2) for v in xs3 @ w_ + b_])
dw, db = (2.0 * xs3).sum(0), 2.0 * 3
w1, b1 = w_ - 1.0 * dw, b_ - 1.0 * db                 # lr 1.0
print("dw", dw.tolist(), "db", db, "-> w", [round(float(v), 1) for v in w1], "b", round(b1, 1))
print("z after  :", [round(float(v), 1) for v in xs3 @ w1 + b1], "<- all negative: ReLU gives 0 and gradient 0, forever")

# Measured on the toy: dead units per layer, lr 1.0 vs 0.1.
_, _, a1, DD1 = run_net(mlp(3), 1.0, track_dead=True)
_, _, a2, DD2 = run_net(mlp(3), 0.1, track_dead=True)
print("dead share per layer, step 0        :", [round(v, 3) for v in DD1[0]])
print("dead share per layer, step 100, lr 1:", [round(v, 3) for v in DD1[-1]], "| accuracy", round(a1, 2))
print("dead share per layer, step 100, lr .1:", [round(v, 3) for v in DD2[-1]], "| accuracy", round(a2, 2))
""")
n.code("""
# Clipping by hand: layer norms 3 and 4 -> total 5. With max_norm 1 every gradient is multiplied by 0.2.
p1, p2 = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
p1.grad, p2.grad = torch.tensor([3.0]), torch.tensor([4.0])
ret = torch.nn.utils.clip_grad_norm_([p1, p2], 1.0)
print("returned (norm BEFORE clipping):", float(ret), "| after:", float(p1.grad), float(p2.grad))
q1, q2 = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
q1.grad, q2.grad = torch.tensor([0.3]), torch.tensor([0.4])
ret2 = torch.nn.utils.clip_grad_norm_([q1, q2], 1.0)
print("small gradients (norm", round(float(ret2), 2), ") are left alone:", float(q1.grad), float(q2.grad))
Lc, _, ac, _ = run_net(mlp(3), 5.0, clip=0.5)
print("the lr-5 run again, but clipped to 0.5: finite all the way?", all(math.isfinite(v) for v in Lc), "| last loss", round(Lc[-1], 3), "| still worse than lr 0.5 without clipping:",
      round(run_net(mlp(3), 0.5)[0][-1], 4))
""")

# ---- 6.5 ----------------------------------------------------------------------------
n.md("""
## 6.5 Reading loss curves: 8 shapes

Same toy, 300 minibatch steps, plain SGD. Validation here is 500 fresh points from the same clusters. Train loss is per step in train mode; validation loss is on the whole validation set in eval mode. Eight named shapes, each produced by changing one thing.
""")
n.code("""
Xv5 = mu[Y] + torch.randn(K * PER, D, generator=torch.Generator().manual_seed(77)) * 1.2

class Net5(nn.Module):
    def __init__(s, H=16, drop=0.0, scale=1.0):
        super().__init__()
        s.a, s.m, s.c, s.d = nn.Linear(D, H), nn.Linear(H, H), nn.Linear(H, K), nn.Dropout(drop)
        with torch.no_grad():
            for l in (s.a, s.m, s.c):
                l.weight.mul_(scale)
    def forward(s, x):
        return s.c(s.d(F.relu(s.m(s.d(F.relu(s.a(x)))))))

def curve_run(n=500, bs=64, lr=0.1, steps=300, H=16, drop=0.0, scale=1.0, shuffle=True, sortd=False, leak=False, seed=1):
    torch.manual_seed(seed)
    m = Net5(H, drop, scale)
    sel = torch.randperm(500, generator=torch.Generator().manual_seed(5))[:n]
    if sortd:
        sel = sel.sort().values
    xt, yt = X[sel], Y[sel]
    xv, yv = (xt, yt) if leak else (Xv5, Y)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    gg = torch.Generator().manual_seed(11)
    T, V, A, p = [], [], [], 0
    perm = torch.randperm(n, generator=gg) if shuffle else torch.arange(n)
    for _ in range(steps):
        if p + bs > n:
            p = 0
            perm = torch.randperm(n, generator=gg) if shuffle else torch.arange(n)
        b = perm[p:p + bs]; p += bs
        m.train()
        l = F.cross_entropy(m(xt[b]), yt[b])
        opt.zero_grad(); l.backward(); opt.step()
        T.append(l.item())
        m.eval()
        with torch.no_grad():
            o = m(xv)
            V.append(F.cross_entropy(o, yv).item()); A.append((o.argmax(1) == yv).float().mean().item())
    return T, V, A

runs = {
    "1 healthy": curve_run(),
    "2 overfit": curve_run(n=30, bs=30, H=64, lr=0.3),
    "3 underfit": curve_run(H=2),
    "4 lr too high": curve_run(lr=1.5),
    "5 lr too low": curve_run(lr=0.01),
    "6 plateau (bad init)": curve_run(scale=0.05, lr=0.5),
    "7 spikes (sorted data)": curve_run(shuffle=False, sortd=True, bs=50),
    "8 val better than train": curve_run(H=64, drop=0.5),
}
mean_ = lambda v: sum(v) / len(v)
print(f"{'shape':26s} train(first->last)   val(last)  val(min)  gap   acc")
for k, (T, V, A) in runs.items():
    print(f"{k:26s} {T[0]:.3f} -> {T[-1]:.3f}      {V[-1]:.3f}    {min(V):.3f}   {V[-1] - T[-1]:+.3f} {A[-1]:.2f}")
""")
n.code("""
fig, axs = plt.subplots(2, 4, figsize=(12, 5), sharey=True)
for ax, (k, (T, V, A)) in zip(axs.flat, runs.items()):
    ax.plot(T, color="tab:blue", lw=0.8, label="train")
    ax.plot(V, color="tab:orange", lw=1.2, label="val")
    ax.set_title(k, fontsize=9)
    ax.set_ylim(0, 3)
axs[0, 0].legend(fontsize=8)
plt.tight_layout()
plt.show()
""")
n.code("""
# A leak looks like a perfect run: validating on the training points gives a val curve that just follows train.
T, V, A = curve_run(n=30, bs=30, H=64, lr=0.3, leak=True)
print("leaky validation (val = train points): val last", round(V[-1], 3), "| acc", A[-1], "<- too good")
print("honest validation, same run          : val last", round(runs["2 overfit"][1][-1], 3), "| acc", round(runs["2 overfit"][2][-1], 2))
""")
n.code("""
# Reading helpers: the first step below a threshold, a moving average, and the log scale.
first_below = lambda L, t: next((i for i, v in enumerate(L) if v < t), None)
for k in ("1 healthy", "5 lr too low", "4 lr too high"):
    print(f"{k:16s} first step with val loss < 0.5:", first_below(runs[k][1], 0.5))

def ema(vals, beta=0.9):
    out, s = [], vals[0]
    for v in vals:
        s = beta * s + (1 - beta) * v
        out.append(s)
    return out

noisy = curve_run(bs=8)[0]
sm = ema(noisy)
print("batch size 8, last 100 steps: raw spread", round(max(noisy[-100:]) - min(noisy[-100:]), 3), "| EMA(0.9) spread", round(max(sm[-100:]) - min(sm[-100:]), 3))
print("EMA step by hand: 0.9 * 0.374 + 0.1 * 0.847 =", round(0.9 * 0.374 + 0.1 * 0.847, 3))
Th = runs["1 healthy"][0]
print("on a log scale a loss falling 2.36 -> 0.001 spans", round(math.log10(Th[0] / 0.001), 2), "decades; ln 10 =", round(LN10, 3), "is the starting line")
""")

# ---- 6.6 ----------------------------------------------------------------------------
n.md("""
## 6.6 Logging grad/activation stats in torchwheel

`torchwheel.Trainer` can log the gradient norm every epoch (`log_grad_norm=True`). For per-layer gradients and activation statistics, which the package does not have, we write a small logger here with forward hooks.
""")
n.code("""
from torchwheel import Trainer, TrainConfig, seed_everything

class ToyBatches:
    # the smallest loader the Trainer accepts: iterable of (x, y) with a length
    def __init__(self, x, y, bs, shuffle=False, seed=0):
        self.x, self.y, self.bs, self.shuffle = x, y, bs, shuffle
        self.g = torch.Generator().manual_seed(seed)
    def __len__(self):
        return (len(self.y) + self.bs - 1) // self.bs
    def __iter__(self):
        order = torch.randperm(len(self.y), generator=self.g) if self.shuffle else torch.arange(len(self.y))
        for i in range(len(self)):
            b = order[i * self.bs:(i + 1) * self.bs]
            yield self.x[b], self.y[b]

train_ld, val_ld = ToyBatches(X, Y, 50, shuffle=True, seed=3), ToyBatches(Xv, Yv, 200)
seed_everything(1)
cfg = TrainConfig(name="toy", epochs=10, opt="sgd", lr=0.5, schedule="constant", log_grad_norm=True, seed=1)
res = Trainer(make(1), cfg, device="cpu").fit(train_ld, val_ld)
print("epoch  train loss  val acc  grad norm mean  grad norm max")
for h in res["history"]:
    print(f"{h['epoch']:5d}  {h['train_loss']:10.3f}  {h['val_acc']:7.3f}  {h['grad_norm_mean']:14.3f}  {h['grad_norm_max']:13.3f}")
""")
n.code("""
class StatsLogger:
    # Forward hooks record activation stats per layer; log_grads() reads gradient norms after backward().
    def __init__(self, model):
        self.model, self.acts, self.hooks = model, {}, []
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.ReLU, nn.Sigmoid, nn.Tanh)):
                self.hooks.append(mod.register_forward_hook(self._hook(name)))
    def _hook(self, name):
        def fn(mod, inp, out):
            o = out.detach()
            self.acts[name] = {"mean": float(o.mean()), "std": float(o.std()), "zero_frac": float((o == 0).float().mean())}
        return fn
    def grads(self):
        return {n_: (float(p.grad.norm()), float(p.detach().norm())) for n_, p in self.model.named_parameters() if p.grad is not None and p.ndim == 2}
    def close(self):
        for h in self.hooks:
            h.remove()

def report(name, m, lr):
    log = StatsLogger(m)
    m.zero_grad()
    F.cross_entropy(m(xb), yb).backward()
    print(f"-- {name}")
    for k, v in log.acts.items():
        print(f"   act  {k:3s} mean {v['mean']:7.3f}  std {v['std']:6.3f}  zero {v['zero_frac']:.2f}")
    for k, (gn, wn) in log.grads().items():
        print(f"   grad {k:8s} norm {gn:9.2e}  update/weight {lr * gn / wn:9.2e}")
    log.close()

report("healthy ReLU net, 3 hidden", mlp(3), 0.1)
report("sigmoid net, 10 hidden (vanishing)", mlp(10, "sigmoid"), 0.1)
""")
n.code("""
# What to read: ReLU zero fraction near 0.5 is normal; near 1.0 means dead units. Update/weight ratio about 1e-3: healthy;
# far below: nothing is learning; far above: unstable. Logging this every few steps costs almost nothing.
m_dead = mlp(3)
run_net(m_dead, 1.0, steps=100)
report("ReLU net after 100 steps at lr 1.0", m_dead, 1.0)
""")

# ---- 6.7 / 6.8 ----------------------------------------------------------------------------
n.md("""
## 6.7 Broken-runs gallery 1-4

Eight small runs. Each has exactly one planted bug. For each: the symptom, then the check that finds it. All use the toy and the checks above. The functions below run a bug and print a one-line verdict from every check, so you can see which check is the right one for which bug.
""")
n.code("""
LN10_TOL = 0.1
def verdicts(bug):
    m, L, r = train_run(bug, xb, yb, 200)
    expect = 586 if bug != "no_eval" else 32 * 8 + 32 + 32 * 32 + 32 + 32 * 10 + 10
    ratio = r["gtot3"] / r["gtot1"] if r["gtot1"] > 0 else float("nan")
    c2 = abs(L[0] - LN10) > LN10_TOL
    c3 = not (L[-1] < 0.05)
    c4 = (any(v == 0.0 or not math.isfinite(v) for v in r["grad_layers"]) or not math.isfinite(ratio) or ratio > 2
          or r["moved1"] == 0.0 or r["n_opt_own"] != expect or r["n_model"] != expect)
    _, L5, _ = train_run(bug, X, Y, 30)
    c5 = not (L5[-1] < 0.9 * L5[0])
    m6, L6, _ = train_run(bug, X, Y, 200)
    va = acc(m6, Xv, Yv, keep_mode=(bug == "no_eval"))
    va2 = acc(m6, Xv, Yv, keep_mode=(bug == "no_eval"))
    c6 = va < 0.8 or va != va2
    return {"init": L[0], "overfit_last": L[-1], "ratio": ratio, "moved": r["moved1"], "n_model": r["n_model"], "n_opt": r["n_opt_own"],
            "lr30_last": L5[-1], "val_acc": va, "flags": (c2, c3, c4, c5, c6)}

def show(bug, what):
    v = verdicts(bug)
    print(f"BUG: {what}")
    print(f"  init loss {v['init']:.3f} | overfit-one-batch last loss {v['overfit_last']:.3f} | grad norm step3/step1 {v['ratio']:.2f}")
    print(f"  params model/optimizer {v['n_model']}/{v['n_opt']} | moved after step 1: {v['moved']:.3f} | 30-step loss {v['lr30_last']:.3f} | val acc {100 * v['val_acc']:.1f} %")
    print("  flagged by (2 init, 3 overfit, 4 grads/params, 5 lr, 6 eval):", [c for c, f in zip((2, 3, 4, 5, 6), v["flags"]) if f] or "nothing")
    return v

TABLE = {}
TABLE["none"] = show("none", "no bug (reference)")
""")
n.md("**Bug 1: the optimizer holds the wrong model** (a stale copy from an earlier cell). Loss is flat at 2.3. Found by check 4 (the optimizer owns 0 of 586 parameters, nothing moves) and check 3.")
n.code("""
TABLE["wrong_opt"] = show("wrong_opt", "optimizer built on a leftover model")
""")
n.md("**Bug 2: `zero_grad()` forgotten.** Gradients pile up from step to step, so the gradient norm grows. Found by check 4 (norm ratio) and check 3.")
n.code("""
TABLE["zero_grad"] = show("zero_grad", "opt.zero_grad() only on the first step")
""")
n.md("**Bug 3: double softmax.** The loss starts at ln 10, learns a little, and stalls well above zero. Found by check 3 (overfit one batch) and the lr sweep, not by the init check.")
n.code("""
TABLE["double_softmax"] = show("double_softmax", "softmax inside the model, then cross_entropy")
""")
n.md("**Bug 4: an unregistered layer.** The middle layer lives in a Python list, so `parameters()` never sees it: it stays at its random init and is not in the optimizer. Found by counting parameters: 314 instead of 586.")
n.code("""
TABLE["unreg"] = show("unreg", "layer stored in a plain list")
print("hand count of what PyTorch can see:", 144 + 170, "= 586 - 272 (the missing middle layer)")
""")

n.md("""
## 6.8 Broken-runs gallery 5-8
""")
n.md("**Bug 5: learning rate too high.** The loss jumps up or becomes `nan`. Found by the gradient check (the norm explodes) and the lr sweep.")
n.code("""
TABLE["lr_high"] = show("lr_high", "learning rate 20 instead of 0.5")
""")
n.md("**Bug 6: shuffled labels.** The labels no longer match the points. The model can still memorise 20 of them (check 3 passes), but it cannot generalise. Found by validation accuracy (check 6): chance level while train loss is near zero.")
n.code("""
TABLE["shuffled"] = show("shuffled", "labels shuffled relative to the inputs")
""")
n.md("**Bug 7: no `eval()`.** Dropout stays active while evaluating, so the score changes between two calls on the same weights. Found by check 6: evaluate twice and compare.")
n.code("""
TABLE["no_eval"] = show("no_eval", "dropout 0.3, evaluated in train mode")
""")
n.md("**Bug 8: inputs on the wrong scale** (0-255 style values instead of normalised). The first loss is far above ln 10. Found by check 2.")
n.code("""
def scale_bug():
    # the 6.2 model (net()) on inputs around 128 instead of around 0
    xs = 128 + 40 * X
    m = net()
    with torch.no_grad():
        init = float(F.cross_entropy(m(xs[idx7]), yb7))
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    Ls = []
    for _ in range(100):
        loss = F.cross_entropy(m(xs), Y)
        opt.zero_grad(); loss.backward(); opt.step()
        Ls.append(loss.item())
    print("BUG: inputs around 128 instead of around 0")
    print(f"  init loss {init:.3f} (ln 10 = {LN10:.3f}) -> check 2 FAILS")
    print("  loss over 100 steps at lr 0.5:", [round(v, 2) for v in Ls[:3]], "...", round(Ls[-1], 3), "| peak", f"{max(Ls):.1e}")
    print("  the fix: normalise with TRAIN statistics (Chapter 4), then the same net starts at", round(L(net(), xb7, yb7), 3))
scale_bug()
""")
n.md("The summary: which check catches which bug. A mark means the check raised a flag; a bug with one mark depends on that one check.")
n.code("""
cols = ("2 init", "3 overfit", "4 grads", "5 lr", "6 eval")
print(f"{'bug':16s} " + " ".join(f"{c:>9s}" for c in cols))
for bug, v in TABLE.items():
    print(f"{bug:16s} " + " ".join(f"{'X' if f else '.':>9s}" for f in v["flags"]))
print(f"{'scale (bug 8)':16s} " + " ".join(f"{'X' if c == 0 else '.':>9s}" for c in range(5)))
print("Different bugs trip different checks: that is why the list has six steps, not one.")
""")

out = Path(__file__).resolve().parent.parent / "ch06" / "ch06.ipynb"
n.save(out)
print("wrote", out, len(n.cells), "cells")
