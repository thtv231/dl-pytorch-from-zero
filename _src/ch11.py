"""Source of repo/ch11/ch11.ipynb - Chapter 11: Transfer learning with foundation models (probe, partial fine-tune, LoRA by hand, preprocessing, timm live, PEFT live). Build: py -3.12 repo/_src/ch11.py"""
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
    chunks, cur = [], starts[0]
    for a, b in zip(starts[1:], starts[2:] + [None]):
        pass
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
            super().code(part)


n = Book()
n.md(r"""
# Chapter 11: Transfer learning with foundation models: probe, fine-tune, LoRA

Every theory lesson of this chapter has one small example whose numbers you can check on paper. This notebook recomputes them, one section per lesson, and `assert`s that they match what the lesson showed. Each section opens with a short theory cell (the idea, the formula, the hand calculation), then the code. The two live lessons use real pretrained weights.

- 11.1 Transfer learning: parameters of the backbone, shapes of a 64x64 tile, the 7,690-number head.
- 11.2 Probe vs fine-tune vs scratch: a 14-number network by hand, the cached features, the memory bill.
- 11.3 Partial fine-tuning: stage by stage parameter counts, two learning rates, BatchNorm vs LayerNorm.
- 11.4 LoRA by hand: a rank-1 update, one gradient step, the merge, the count for `convnext_tiny`.
- 11.5 Preprocessing must match the weights: mean, std, resize, crop, BGR, uint8.
- 11.6 Live: `timm` backbones, ConvNeXt and a self-supervised ViT (DINO), features on EuroSAT, a linear probe.
- 11.7 Live: LoRA with PEFT on `convnext_tiny`, compared with the probe.
- Experiments 11.8 and 11.9: the data-size curve and rung 6 (quoted at the end, run in `../experiments/e11_8.ipynb`).

**Device.** Sections 11.1 to 11.5 need no weights and take seconds. Sections 11.6 and 11.7 download pretrained weights from the Hugging Face hub (public, no token, about 110 MB + 90 MB). On a Colab T4 they run at 224x224 on a few thousand tiles. On a CPU they fall back to 112x112 and a few hundred tiles, and the whole notebook finishes in a few minutes. The last cell prints the runtime.
""")
n.code("""
# On Colab run this once (versions used for the lessons):  %pip install timm==1.0.32 peft==0.22.0
import sys, os, math, time
from pathlib import Path
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"          # silence download bars (harmless)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"       # Windows cache notice (harmless)
os.environ["HF_HUB_VERBOSITY"] = "error"                 # "unauthenticated request" notice (harmless)
import warnings
warnings.filterwarnings("ignore", message="IProgress not found")   # only the missing-ipywidgets notice
ON_COLAB = "google.colab" in sys.modules
TW = Path("..") / "torchwheel_dev"                        # the course package, one folder up
if not TW.exists():                                        # Colab starts in /content
    TW = Path("/content/repo/torchwheel_dev")
if not TW.exists():                                        # the unpacked course package
    TW = Path("/content/tw")
sys.path.insert(0, str(TW.resolve()))
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision, timm, peft
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
print("timm", timm.__version__, "| peft", peft.__version__)
""")
n.code("""
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
T_NB = time.time()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU = DEVICE.type == "cuda"
print("device:", DEVICE, "|", torch.cuda.get_device_name(0) if GPU else "no CUDA GPU: small CPU run")
npar = lambda m: sum(p.numel() for p in m.parameters())
close = lambda a, b, tol=0.0051: bool(torch.allclose(torch.as_tensor(a, dtype=torch.float32),
                                                     torch.as_tensor(b, dtype=torch.float32), atol=tol))
""")
n.code("""
from torchwheel.data import load_eurosat, stratified_split, channel_stats
NB_DIR = Path("/content/repo/ch11") if ON_COLAB else Path.cwd()
DEFAULT = NB_DIR / ".." / ".." / "data" / "eurosat" / "EuroSAT_RGB"
DATA_DIR = Path(os.environ.get("EUROSAT_DIR", DEFAULT))
if not DATA_DIR.is_dir():                                  # EuroSAT: Zenodo record 7711810, MIT, 94.7 MB
    import urllib.request, zipfile
    zip_path = DATA_DIR.parent / "EuroSAT_RGB.zip"
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    print("EuroSAT not found, downloading", zip_path)
    urllib.request.urlretrieve("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip", zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR.parent)
""")
n.code("""
X_all, Y_all = load_eurosat(DATA_DIR, cache=DATA_DIR.parent / "eurosat_u8.pt")   # 27,000 tiles, uint8
sp = stratified_split(Y_all)                               # 80/10/10 per class, seed 0 (Chapters 4 to 9)
tr, va, te = (torch.tensor(sp[k]) for k in ("train", "val", "test"))
print("tiles", tuple(X_all.shape), X_all.dtype, "| train / val / test", len(tr), len(va), len(te))
assert X_all.shape == (27000, 3, 64, 64) and (len(tr), len(va), len(te)) == (21600, 2700, 2700)
""")

# ---- 11.1 ----------------------------------------------------------------------------
n.md(r"""
## 11.1 Transfer learning: start from a backbone someone else paid for

A network trained from scratch on 1,000 EuroSAT tiles (100 per class) has to find edges, textures and shapes with only $1000$ examples. ImageNet-1k has about 1.28 million photos in 1,000 classes, so a backbone pretrained there has already learned them. Transfer learning keeps that backbone and trains a small new head for our 10 classes.

The backbone is `convnext_tiny`. With its 1,000-class head it has $28{,}589{,}128$ parameters, of which the head is $768\cdot 1000 + 1000 = 769{,}000$. Our head is a `Linear(768, 10)`:

$$768\cdot 10 + 10 = 7{,}690, \qquad 27{,}820{,}128 + 7{,}690 = 27{,}827{,}818 .$$

A 64x64 tile through the four stages gives maps of $16^2, 8^2, 4^2, 2^2$; the usual 224x224 gives $7^2$ at the end. Resizing 64 to 224 multiplies the side by $3.5$ and the pixel count by $3.5^2 = 12.25$.

Hand calculation of a head on 4 features, 3 classes: $\text{logits} = Wf + b$ with $f=[1,0,2,-1]$. Class 0: $0.5\cdot1+1\cdot0-0.5\cdot2+2\cdot(-1)=-2.5$, plus $b_0=0.5$ gives $-2$. The same way the other two give $2$ and $-1.5$; the head has $12+3=15$ parameters.
""")
n.code("""
from torchwheel.models import SmallCNN, ResNetMini, ConvNeXtMini
scratch = {"SmallCNN": npar(SmallCNN()), "ResNetMini": npar(ResNetMini()), "ConvNeXtMini": npar(ConvNeXtMini())}
print("from scratch:", scratch)
per_tile = scratch["ConvNeXtMini"] / 1000
print(f"1,000 tiles = {1000 / 27000 * 100:.1f} % of EuroSAT; {per_tile:.2f} parameters per tile")
assert scratch == {"SmallCNN": 288_746, "ResNetMini": 696_618, "ConvNeXtMini": 412_970}   # lesson 11.1 shows these
assert round(1000 / 27000 * 100, 1) == 3.7 and round(per_tile, 2) == 412.97
""")
n.code("""
net1000 = timm.create_model("convnext_tiny.fb_in1k", pretrained=False)        # architecture only, no download
head1000 = npar(net1000.head.fc)
print("convnext_tiny, 1000 classes:", f"{npar(net1000):,}", "| head", f"{head1000:,}")
print("body (everything but the head):", f"{npar(net1000) - head1000:,}")
assert npar(net1000) == 28_589_128 and head1000 == 769_000        # lesson 11.1 shows 28,589,128 and 769,000
assert npar(net1000) - head1000 == 27_820_128
print("ratio ImageNet photos / our 1,000 tiles: about", 1_280_000 // 1000)
""")
n.code("""
net = timm.create_model("convnext_tiny.fb_in1k", pretrained=False, num_classes=10)   # the model of the chapter
def stage_parts(m):                                        # lesson order: stem, stage 1, down, stage 2, ...
    s = m.stages
    return [m.stem, s[0], s[1].downsample, s[1].blocks, s[2].downsample, s[2].blocks,
            s[3].downsample, s[3].blocks]
sizes = [npar(p) for p in stage_parts(net)]
print("parts:", sizes, "| final norm", npar(net.head.norm), "| head", npar(net.head.fc))
assert sizes == [4896, 237888, 74112, 918144, 295680, 10817280, 1181184, 14289408]   # lesson 11.1
assert npar(net.head.norm) == 1536 and npar(net.head.fc) == 7690 and npar(net) == 27_827_818
""")
n.code("""
def maps(side):
    x, out = net.stem(torch.zeros(1, 3, side, side)), []
    for s in net.stages:
        x = s(x); out.append(list(x.shape[1:]))
    return out
with torch.no_grad():
    m64, m224 = maps(64), maps(224)
print("64x64 tile:", m64, "| 224x224:", m224[-1])
assert m64 == [[96, 16, 16], [192, 8, 8], [384, 4, 4], [768, 2, 2]] and m224[-1] == [768, 7, 7]
assert 224 / 64 == 3.5 and 224**2 / 64**2 == 12.25 and 64 * 64 == 4096 and 224 * 224 == 50176
""")
n.code("""
f = torch.tensor([1.0, 0.0, 2.0, -1.0])
W = torch.tensor([[0.5, 1.0, -0.5, 2.0], [0.0, 1.0, 1.0, 0.0], [-1.0, 0.5, 0.0, 1.0]])
b = torch.tensor([0.5, 0.0, 0.5])
print("W * f (class 0 terms):", (W * f)[0].tolist(), "| logits:", (W @ f + b).tolist())
assert (W * f)[0].tolist() == [0.5, 0.0, -1.0, -2.0]                  # lesson 11.1 shows 0.5, 0, -1, -2
assert (W @ f + b).tolist() == [-2.0, 2.0, -1.5] and W.numel() + b.numel() == 15
""")
n.code("""
full = npar(net); probe_n = npar(net.head.fc); last = npar(net.stages[3].blocks) + probe_n
print(f"probe {probe_n:,} ({probe_n / full * 100:.3f} %) | last stage + head {last:,} "
      f"({last / full * 100:.1f} %) | full {full:,}")
assert (probe_n, last, full) == (7690, 14_297_098, 27_827_818)       # lesson 11.1 shows these three counts
assert round(probe_n / full * 100, 3) == 0.028 and round(last / full * 100, 1) == 51.4
assert round(full / 412_970, 1) == 67.4 and round(full / 1000, 2) == 27827.82 and probe_n / 1000 == 7.69
""")
n.code("""
W768 = 768 * 768
print("one 768 x 768 matrix:", f"{W768:,}", "| rank-4 update 4 x (768 + 768) =", 4 * (768 + 768),
      f"({4 * 1536 / W768 * 100:.2f} %)")
assert W768 == 589_824 and 4 * (768 + 768) == 6144 and round(4 * 1536 / W768 * 100, 2) == 1.04   # lesson 11.1
width, classes = 384, 5
print("exercise: head on width 384, 5 classes:", width * classes, "+", classes, "=", width * classes + classes)
assert width * classes == 1920 and width * classes + classes == 1925
""")

# ---- 11.2 ----------------------------------------------------------------------------
n.md(r"""
## 11.2 Linear probe vs full fine-tune vs from scratch

Three ways to use a backbone $f=B(x)$ with a head $z=W_h f + b_h$ and loss $L=z_1-z_0$ (a toy loss with $\partial L/\partial z=[-1,1]$):

- **from scratch:** random $B$ and $W_h$, all 14 numbers train;
- **probe:** pretrained $B$ frozen, only the 8 head numbers train;
- **fine-tune:** pretrained $B$ and head train, with a small learning rate.

Toy backbone $W_b$ ($3\times2$), $x=[1,2]$, ReLU: $\text{pre}=W_bx=[1.5,2.5,3]$, so $f=[1.5,2.5,3]$. With $W_h=\begin{pmatrix}0.5&0&-1\\0&1&0.5\end{pmatrix}$: $z=[-2.25,4]$ and $L=6.25$. The backward pass gives $\partial L/\partial W_h=\begin{pmatrix}-1.5&-2.5&-3\\1.5&2.5&3\end{pmatrix}$ and $\partial L/\partial f=W_h^\top[-1,1]^\top=[-0.5,1,1.5]$, so $\partial L/\partial W_b = \partial L/\partial f \otimes x$.

A probe never needs the backbone twice, so its features can be **cached**: one forward pass per tile, then 10 epochs cost 1 backbone pass (10 without the cache). A big learning rate on pretrained weights destroys them: with lr 1.0 the first step turns two of three features into ReLU zeros.
""")
n.code("""
x = torch.tensor([1.0, 2.0])
Wb = torch.tensor([[0.5, 0.5], [0.5, 1.0], [-1.0, 2.0]], requires_grad=True)
Wh = torch.tensor([[0.5, 0.0, -1.0], [0.0, 1.0, 0.5]], requires_grad=True)
bh = torch.zeros(2, requires_grad=True)
f = torch.relu(Wb @ x); z = Wh @ f + bh; L = z[1] - z[0]
f.retain_grad(); L.backward()
print("f", f.tolist(), "z", z.tolist(), "L", L.item(), "\\ndWh", Wh.grad.tolist(), "\\ndf", f.grad.tolist())
assert f.tolist() == [1.5, 2.5, 3.0] and z.tolist() == [-2.25, 4.0] and L.item() == 6.25   # lesson 11.2
assert Wh.grad.tolist() == [[-1.5, -2.5, -3.0], [1.5, 2.5, 3.0]] and bh.grad.tolist() == [-1.0, 1.0]
assert f.grad.tolist() == [-0.5, 1.0, 1.5]
assert Wb.grad.tolist() == [[-0.5, -1.0], [1.0, 2.0], [1.5, 3.0]]
assert Wb.numel() == 6 and Wh.numel() + bh.numel() == 8 and Wb.numel() + 8 == 14
""")
n.code("""
lr = 0.1
Wh0, bh0, Wb0 = Wh.detach().clone(), bh.detach().clone(), Wb.detach().clone()
Wh_probe = Wh0 - lr * Wh.grad; bh_probe = bh0 - lr * bh.grad     # probe: Wb is not touched
print("probe step: Wh", Wh_probe.tolist(), "bh", bh_probe.tolist())
assert close(Wh_probe, [[0.65, 0.25, -0.7], [-0.15, 0.75, 0.2]], 1e-6)   # lesson 11.2
assert close(bh_probe, [0.1, -0.1], 1e-6)
wb = torch.tensor([[0.3, 0.1], [0.1, 0.2], [0.2, 0.3]])          # a scratch network: all 14 numbers small
wh = torch.tensor([[0.1, -0.2, 0.1], [0.2, 0.1, -0.1]])
zs = wh @ (wb @ x)
print("scratch f", (wb @ x).tolist(), "L", round((zs[1] - zs[0]).item(), 4))
assert close(wb @ x, [0.5, 0.5, 0.8], 1e-6) and close(zs[1] - zs[0], 0.04, 1e-6)   # lesson 11.2: L = 0.04
""")
n.code("""
def one_step(lr_b):
    Wb2 = Wb0.clone().requires_grad_(True)
    f2 = torch.relu(Wb2 @ x); z2 = Wh0 @ f2; (z2[1] - z2[0]).backward()
    Wn = (Wb2 - lr_b * Wb2.grad).detach()
    return Wn, torch.relu(Wn @ x), Wb2.grad.norm().item() * lr_b / Wb0.norm().item() * 100
Ws, fs_, rel_s = one_step(0.01); Wbg, fb_, rel_b = one_step(1.0)
print("lr 0.01:", Ws.tolist(), "f", fs_.tolist(), f"| weights move {rel_s:.2f} %")
print("lr 1.0 :", Wbg.tolist(), "f", fb_.tolist(), f"| weights move {rel_b:.1f} %")
assert close(Ws, [[0.505, 0.51], [0.49, 0.98], [-1.015, 1.97]], 1e-6)   # lesson 11.2
assert close(fs_, [1.525, 2.45, 2.925], 1e-6)
assert close(Wbg, [[1.0, 1.5], [-0.5, -1.0], [-2.5, -1.0]], 1e-6) and fb_.tolist() == [4.0, 0.0, 0.0]
assert round(rel_s, 2) == 1.61 and round(rel_b, 1) == 161.0
assert int((fb_ == 0).sum()) == 2 and int((fs_ == 0).sum()) == 0
""")
n.code("""
def train_bytes(total, trainable):             # fp32 weights + gradient + Adam's two moments (per trainable number)
    return total * 4 + trainable * 4 + trainable * 8
total = 27_827_818
for name, k in [("probe", 7690), ("full", total)]:
    print(f"{name:6s} trainable {k:>10,} -> {train_bytes(total, k):>12,} bytes")
assert train_bytes(total, 7690) == 111_403_552 and train_bytes(total, total) == 445_245_088   # lesson 11.2
assert total * 4 == 111_311_272 and total * 16 == 445_245_088
assert 445_245_088 / 111_403_552 > 3.99 and 1000 * 768 * 4 == 3_072_000
print("cache for 1,000 tiles:", 1000 * 768 * 4 / 1e6, "MB")
""")
n.code("""
width, classes = 512, 10
head_n = width * classes + classes
print("exercise: head on width 512 x 10 classes:", head_n, "| Adam state numbers", 2 * head_n, "| bytes", 2 * head_n * 4)
assert head_n == 5130 and 2 * head_n == 10_260 and 2 * head_n * 4 == 41_040       # lesson 11.2 exercise 2
""")

# ---- 11.3 ----------------------------------------------------------------------------
n.md(r"""
## 11.3 Partial fine-tuning: freeze, unfreeze the last stage, lower the learning rate

The seven groups of `convnext_tiny`, in the order of the lesson: stem 4,896; stage 1 312,000; stage 2 1,213,824; stage 3 11,998,464; stage 4 14,289,408; final norm 1,536; head 7,690. Stage 4 alone is $14{,}289{,}408/27{,}827{,}818 = 51.35\,\%$. The three recipes are the groups that train: probe = head; last stage = stage 4 + head = $14{,}297{,}098$; full = all.

Frozen layers get no gradient: `p.requires_grad_(False)` stops the backward pass at the first trainable layer, so stages 1 to 3 never receive a gradient when only stage 4 trains. The optimizer gets **two groups**, backbone at lr $10^{-4}$ and head at $10^{-3}$. Hand check with $w_0=1$ and gradient 2: SGD moves $0.01\cdot2=0.02$ at the small rate and $0.1\cdot2=0.2$ at the big one; Adam's first step moves about the learning rate itself (0.01 and 0.1).

**BatchNorm vs LayerNorm.** BatchNorm keeps running statistics, $r\leftarrow(1-m)\,r+m\,\mu_\text{batch}$ with $m=0.1$. For the batch $[2,4,6,8]$: $\mu=5$, unbiased variance $6.6667$, so after one step $r_\mu=0.1\cdot5=0.5$ and $r_{\sigma^2}=0.9+0.1\cdot6.6667=1.5667$. A frozen BatchNorm layer must also be in `eval()` mode, or it keeps updating. `convnext_tiny` has 0 BatchNorm and 23 LayerNorm layers: nothing to protect.
""")
n.code("""
def groups_of(m):                                          # the seven groups, in the order of the lesson
    s = m.stages
    return {"stem": [m.stem], "stage 1": [s[0], s[1].downsample],
            "stage 2": [s[1].blocks, s[2].downsample], "stage 3": [s[2].blocks, s[3].downsample],
            "stage 4": [s[3].blocks], "norm": [m.head.norm], "head": [m.head.fc]}
G = groups_of(net)
count = {k: sum(npar(m) for m in v) for k, v in G.items()}
print(count, "| total", sum(count.values()))
assert count == {"stem": 4896, "stage 1": 312_000, "stage 2": 1_213_824, "stage 3": 11_998_464,   # lesson 11.3
                 "stage 4": 14_289_408, "norm": 1536, "head": 7690} and sum(count.values()) == 27_827_818
print({k: round(v / 27_827_818 * 100, 3) for k, v in count.items()})
assert round(count["stage 4"] / 27_827_818 * 100, 2) == 51.35
""")
n.code("""
def freeze_except(m, keep):
    for p in m.parameters():
        p.requires_grad_(False)
    for name in keep:
        for mod in G[name]:
            for p in mod.parameters():
                p.requires_grad_(True)
RECIPES = {"probe": ["head"], "last stage": ["stage 4", "head"], "full": list(G)}
tr_count = {}
for r, keep in RECIPES.items():
    freeze_except(net, keep); tr_count[r] = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(tr_count)
assert tr_count == {"probe": 7690, "last stage": 14_297_098, "full": 27_827_818}   # lesson 11.3
assert 27_827_818 - tr_count["last stage"] == 13_530_720 and 27_827_818 - tr_count["probe"] == 27_820_128
""")
n.code("""
freeze_except(net, RECIPES["last stage"])
net(torch.randn(2, 3, 64, 64)).sum().backward()
has_grad = {k: any(p.grad is not None for m in v for p in m.parameters()) for k, v in G.items()}
print(has_grad)
assert has_grad == {"stem": False, "stage 1": False, "stage 2": False, "stage 3": False,   # lesson 11.3
                    "stage 4": True, "norm": False, "head": True}
bb, hd = list(G["stage 4"][0].parameters()), list(G["head"][0].parameters())
opt = torch.optim.AdamW([{"params": bb, "lr": 1e-4}, {"params": hd, "lr": 1e-3}], weight_decay=0.05)
n_opt = sum(p.numel() for g in opt.param_groups for p in g["params"])
print("in the optimizer:", n_opt, "| lrs", [g["lr"] for g in opt.param_groups])
assert n_opt == 14_297_098 and opt.param_groups[0]["lr"] == 1e-4
""")
n.code("""
w0, g0 = 1.0, 2.0
sgd = {lr: w0 - lr * g0 for lr in (0.01, 0.1)}
moves = {}
for lr in (0.01, 0.1):                                    # Adam, one step on a scalar with gradient 2
    p = torch.nn.Parameter(torch.tensor(w0)); o = torch.optim.Adam([p], lr=lr)
    p.grad = torch.tensor(g0); o.step()
    moves[lr] = round(w0 - p.item(), 4)
print("SGD:", sgd, "| Adam moves:", moves)
assert close(list(sgd.values()), [0.98, 0.8], 1e-6) and moves == {0.01: 0.01, 0.1: 0.1}   # lesson 11.3
""")
n.code("""
bn = nn.BatchNorm1d(1, momentum=0.1)
batch = torch.tensor([2.0, 4.0, 6.0, 8.0]).view(4, 1)
bn.train(); seq = [0.0]
for _ in range(3):
    bn(batch); seq.append(round(bn.running_mean.item(), 4))
bn1 = nn.BatchNorm1d(1, momentum=0.1); bn1(batch)
print("running mean after 0..3 steps", seq, "| after 1 step: var", round(bn1.running_var.item(), 4))
assert seq == [0.0, 0.5, 0.95, 1.355] and batch.mean().item() == 5.0   # lesson 11.3
assert round(batch.var().item(), 4) == 6.6667 and round(bn1.running_var.item(), 4) == 1.5667
fresh = nn.BatchNorm1d(1).eval()
assert close(fresh(batch).flatten(), [2, 4, 6, 8], 1e-3)  # eval(): running mean 0, var 1, the batch passes through
""")
n.code("""
BN = nn.modules.batchnorm._BatchNorm
n_ln = sum(isinstance(m, nn.LayerNorm) for m in net.modules())
n_bn = sum(isinstance(m, BN) for m in net.modules())
res = timm.create_model("resnet18", pretrained=False)
res_bn = [m for m in res.modules() if isinstance(m, BN)]
print("convnext_tiny: BatchNorm", n_bn, "LayerNorm", n_ln, "| resnet18: BatchNorm", len(res_bn), "params", f"{npar(res):,}")
assert (n_bn, n_ln) == (0, 23) and len(res_bn) == 20 and npar(res) == 11_689_512   # lesson 11.3
assert sum(npar(m) for m in res_bn) == 9600 and sum(m.running_mean.numel() * 2 for m in res_bn) == 9600
""")
n.code("""
stages = [7690, 7690 + 14_289_408, 7690 + 14_289_408 + 11_998_464, 27_827_818]
print("gradual unfreezing, trainable per two epochs:", stages)
assert stages == [7690, 14_297_098, 26_295_562, 27_827_818]                       # lesson 11.3
assert [round(s / 27_827_818 * 100, 2) for s in stages] == [0.03, 51.38, 94.49, 100.0]
""")

# ---- 11.4 ----------------------------------------------------------------------------
n.md(r"""
## 11.4 LoRA by hand: a low-rank update and its parameter count

Instead of changing a frozen weight matrix $W\in\mathbb{R}^{d_\text{out}\times d_\text{in}}$ we learn a low-rank correction:

$$y = Wx + \frac{\alpha}{r}\, B\,(A x), \qquad A\in\mathbb{R}^{r\times d_\text{in}},\; B\in\mathbb{R}^{d_\text{out}\times r}.$$

$B$ starts at **zero**, so the model starts exactly as the pretrained one. Parameters: $r\,(d_\text{in}+d_\text{out})$ instead of $d_\text{in}d_\text{out}$. For $768\times768$ and $r=8$: $8\cdot1536=12{,}288$ instead of $589{,}824$ ($2.08\,\%$).

Toy ($r=1$, scale $1$): $A=[1,-1,2,1]$, $B=[2,1,-1,3]^\top$, $x=[1,2,0,-1]$. $Ax=1-2+0-1=-2$, so $BAx=-2B=[-4,-2,2,-6]$ and $y=Wx+BAx=[2,2,-1,3]+[-4,-2,2,-6]=[-2,0,1,-3]$. The toy has 8 LoRA numbers against 16 in $W$.

**One step.** With $B=0$: $y_0=Wx=[2,2,-1,3]$, target $[3,1,-1,1]$, $\partial L/\partial y=y-t=[-1,1,0,2]$ and $L=\tfrac12\sum(y-t)^2=3$. The gradient of $B$ is $(\partial L/\partial y)\,(Ax)=[2,-2,0,-4]$; the gradient of $A$ is $B^\top(\partial L/\partial y)\,x^\top=0$ because $B=0$. With lr $0.1$: $B_1=[-0.2,0.2,0,0.4]$, $y_1=[2.4,1.6,-1,2.2]$ and $L=1.08$. At the next step $A$ gets a gradient too: $0.72\cdot x=[0.72,1.44,0,-0.72]$.

**Merge.** After training $W_m=W+\frac{\alpha}{r}BA$ gives the same $y$ with no extra layer.

**Count for `convnext_tiny`.** The 18 blocks hold two Linear layers each (the 1x1 convolutions, written as Linear): $d\to4d$ and $4d\to d$. One block costs $2\cdot r(d+4d)=10\,r\,d$, and $\sum d=3\cdot96+3\cdot192+9\cdot384+3\cdot768=6{,}624$, so $r=8$ gives $10\cdot8\cdot6624=529{,}920$, plus the 7,690 of the head.
""")
n.code("""
W = torch.tensor([[1.0, 0, 2, -1], [0, 1, 1, 0], [2, -1, 0, 1], [1, 1, -1, 0]])
A = torch.tensor([[1.0, -1, 2, 1]]); B = torch.tensor([[2.0], [1], [-1], [3]])
x = torch.tensor([1.0, 2, 0, -1])
Ax = A @ x; BAx = B @ Ax
print("Ax", Ax.tolist(), "| BAx", BAx.tolist(), "| y", (W @ x + BAx).tolist())
assert (B @ A).tolist() == [[2, -2, 4, 2], [1, -1, 2, 1], [-1, 1, -2, -1], [3, -3, 6, 3]]   # lesson 11.4: B A
assert Ax.tolist() == [-2.0] and BAx.tolist() == [-4.0, -2.0, 2.0, -6.0]
assert (W @ x).tolist() == [2.0, 2.0, -1.0, 3.0] and (W @ x + BAx).tolist() == [-2.0, 0.0, 1.0, -3.0]
assert A.numel() + B.numel() == 8 and W.numel() == 16 and 8 / 4 == 2.0   # scale alpha / r = 8 / 4 = 2
""")
n.code("""
t = torch.tensor([3.0, 1.0, -1.0, 1.0])
B0 = torch.zeros(4, 1, requires_grad=True); A1 = A.clone().requires_grad_(True)
y0 = W @ x + (B0 @ (A1 @ x)); loss0 = 0.5 * ((y0 - t) ** 2).sum(); loss0.backward()
print("y0", y0.tolist(), "loss", loss0.item(), "| grad B", B0.grad.flatten().tolist(), "grad A", A1.grad.tolist())
assert y0.tolist() == [2.0, 2.0, -1.0, 3.0] and loss0.item() == 3.0                      # lesson 11.4
assert B0.grad.flatten().tolist() == [2.0, -2.0, 0.0, -4.0] and A1.grad.abs().sum().item() == 0.0
B1 = (B0 - 0.1 * B0.grad).detach().requires_grad_(True); A2 = A.clone().requires_grad_(True)
y1 = W @ x + B1 @ (A2 @ x); loss1 = 0.5 * ((y1 - t) ** 2).sum(); loss1.backward()
print("B1", B1.flatten().tolist(), "y1", y1.tolist(), "loss", round(loss1.item(), 4), "grad A", A2.grad.tolist())
assert close(B1.flatten(), [-0.2, 0.2, 0.0, 0.4], 1e-6) and close(y1, [2.4, 1.6, -1.0, 2.2], 1e-6)
assert round(loss1.item(), 4) == 1.08 and close(A2.grad, [[0.72, 1.44, 0.0, -0.72]], 1e-6)   # 0.72 * x
""")
n.code("""
Wm = W + B1.detach() @ A
print("merged W:\\n", Wm, "\\ny from merged W", (Wm @ x).tolist())
assert close(Wm, [[0.8, 0.2, 1.6, -1.2], [0.2, 0.8, 1.4, 0.2], [2.0, -1.0, 0.0, 1.0],
                  [1.4, 0.6, -0.2, 0.4]], 1e-6)                                      # lesson 11.4
assert close(Wm @ x, y1.detach(), 1e-6)            # the merged matrix gives the same output: no extra layer
big = nn.Linear(768, 768, bias=False); Ab = torch.randn(4, 768) * 0.02; Bb = torch.randn(768, 4) * 0.02
xb = torch.randn(5, 768); scale = 8 / 4
y_lora = big(xb) + scale * (xb @ Ab.T @ Bb.T); y_merged = xb @ (big.weight + scale * Bb @ Ab).T
print("768x768, r=4, alpha=8: merged equals LoRA path:", torch.allclose(y_lora, y_merged, atol=1e-4))
assert torch.allclose(y_lora, y_merged, atol=1e-4)    # lesson 11.4: allclose at atol 1e-4 on a real-size layer
""")
n.code("""
full = 768 * 768
cost = {r: r * (768 + 768) for r in (4, 8, 16)}
print("768 x 768 =", f"{full:,}", "| LoRA params:", cost, "| %:", {r: round(c / full * 100, 2) for r, c in cost.items()})
assert full == 589_824 and cost == {4: 6144, 8: 12_288, 16: 24_576}                       # lesson 11.4
assert [round(c / full * 100, 2) for c in cost.values()] == [1.04, 2.08, 4.17]
fc = [(m.in_features, m.out_features, nme) for nme, m in net.named_modules() if isinstance(m, nn.Linear)]
body = [(i, o) for i, o, nme in fc if "head" not in nme]
print("Linear layers:", len(fc), "| in the body:", len(body), "| head:", len(fc) - len(body))
assert len(fc) == 37 and len(body) == 36                                                  # lesson 11.4: 36 + 1
""")
n.code("""
from collections import Counter
shapes = Counter(body)
print(sorted(shapes.items()))
assert sorted(shapes.items()) == [((96, 384), 3), ((192, 768), 3), ((384, 96), 3), ((384, 1536), 9),   # lesson 11.4
                                  ((768, 192), 3), ((768, 3072), 3), ((1536, 384), 9), ((3072, 768), 3)]
lin = [m for nme, m in net.named_modules() if isinstance(m, nn.Linear) and "head" not in nme]
lin_params = sum(m.weight.numel() + m.bias.numel() for m in lin)
print("body Linear parameters:", f"{lin_params:,}", f"= {lin_params / 27_820_128 * 100:.1f} % of the body")
assert lin_params == 25_911_648 and round(lin_params / 27_820_128 * 100, 1) == 93.1
""")
n.code("""
sum_d = 3 * 96 + 3 * 192 + 9 * 384 + 3 * 768
rows = {}
for r in (4, 8, 16):
    lora = sum(r * (i + o) * c for (i, o), c in shapes.items()); tr_ = lora + 7690
    rows[r] = (lora, tr_, 27_827_818 + lora, round(tr_ / 27_827_818 * 100, 2), tr_ * 8)
    print(f"r={r:2d}: LoRA {lora:>9,} + head 7,690 = {tr_:>9,} ({rows[r][3]} %), Adam {tr_ * 8:,} B")
assert sum_d == 6624 and 10 * 8 * sum_d == 529_920                                        # lesson 11.4: 10 r d
assert {r: v[:2] for r, v in rows.items()} == {4: (264_960, 272_650), 8: (529_920, 537_610),
                                                16: (1_059_840, 1_067_530)}
assert rows[8][2] == 28_357_738 and rows[8][3] == 1.93 and rows[4][3] == 0.98 and rows[16][3] == 3.84
assert rows[8][4] == 4_300_880 and rows[16][4] == 8_540_240 and rows[4][2] == 28_092_778
""")
n.code("""
def mem(total_, trainable):
    return total_ * 4 + trainable * 4 + trainable * 8
full_mem, r8_mem = mem(27_827_818, 27_827_818), mem(28_357_738, 537_610)
extra_full, extra_r8 = full_mem - 27_827_818 * 4, r8_mem - 28_357_738 * 4
print(f"weights + grad + Adam: full {full_mem / 1e6:.1f} MB | LoRA r8 {r8_mem / 1e6:.1f} MB")
print(f"on top of the weights: full {extra_full / 1e6:.1f} MB vs LoRA r8 {extra_r8 / 1e6:.1f} MB")
assert full_mem == 445_245_088 and r8_mem == 119_882_272                                  # lesson 11.4
assert round(extra_r8 / 1e6, 1) == 6.5 and round(extra_full / 1e6, 1) == 333.9
""")
n.code("""
# peak memory on a Colab T4 (batch 64, 224x224, fp32), quoted from e_runs/e12_results.json
T4 = {"probe": 1407.2, "last stage + head": 1515.9, "LoRA r8 + head": 6715.4, "full": 7606.1}   # MiB
cut = (T4["full"] - T4["LoRA r8 + head"]) / T4["full"] * 100
print(T4, "\\nLoRA r8 cuts the peak by", round(cut, 1), "%")
assert round(cut, 1) == 11.7                                                              # lesson 11.4: 11.7 %
d_in, d_out, r = 512, 2048, 8
a, b = r * d_in, d_out * r
print("exercise: 512 -> 2048, r=8: A", a, "B", b, "LoRA", a + b, "full", d_in * d_out)
assert (a, b, a + b, d_in * d_out) == (4096, 16_384, 20_480, 1_048_576)
assert round((a + b) / (d_in * d_out) * 100, 2) == 1.95
""")

# ---- 11.5 ----------------------------------------------------------------------------
n.md(r"""
## 11.5 Preprocessing must match the weights

A pretrained network was trained on inputs scaled to $[0,1]$ and normalised per channel with the ImageNet statistics. Feed it anything else and its first layer sees numbers it has never seen:

$$ z_c = \frac{p_c/255 - \mu_c}{\sigma_c}, \qquad \mu=[0.485,0.456,0.406],\;\sigma=[0.229,0.224,0.225]. $$

One field-green pixel $[96,140,58]$: scaled $[0.3765,0.5490,0.2275]$. With the ImageNet constants $z=[-0.474,0.415,-0.794]$; with EuroSAT's own train statistics ($\mu=[0.3443,0.3803,0.4079]$, $\sigma=[0.2026,0.1367,0.1153]$) $z=[0.159,1.234,-1.565]$. Forgetting the division by 255: $(96-0.485)/0.229=417.1$.

The shipped recipe also resizes and crops. Our tiles are 64x64, so resizing to 236 and cropping 224 (torchvision) drops $236^2-224^2=5{,}520$ pixels, $9.9\,\%$ of the resized image: part of the border of a 64-pixel tile. Channel order matters too: BGR instead of RGB shifts the red channel of this pixel by $-0.651$. A `uint8` tensor into a convolution raises an error (loud); a `uint8` addition wraps silently: $200+100 = 44$.
""")
n.code("""
from torchvision.models import ConvNeXt_Tiny_Weights
tf = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms()          # the preset shipped with the weights: no download
IM, IS = list(tf.mean), list(tf.std)
mean_tr, std_tr = channel_stats(X_all[tr])                     # our own statistics, TRAIN tiles only
OM, OS = [round(float(v), 4) for v in mean_tr], [round(float(v), 4) for v in std_tr]
print("torchvision preset: resize", tf.resize_size, "crop", tf.crop_size, "interpolation", tf.interpolation.value)
print("imagenet", IM, IS, "\\nours    ", OM, OS)
assert IM == [0.485, 0.456, 0.406] and IS == [0.229, 0.224, 0.225]            # lesson 11.5
assert tf.resize_size == [236] and tf.crop_size == [224] and tf.interpolation.value == "bilinear"
assert OM == [0.3443, 0.3803, 0.4079] and OS == [0.2026, 0.1367, 0.1153]      # lesson 4.4 / 11.5
""")
n.code("""
px = torch.tensor([96.0, 140.0, 58.0]); M = lambda v: torch.tensor(v)
sc = px / 255
z_im, z_ours = (sc - M(IM)) / M(IS), (sc - M(OM)) / M(OS)
z_nodiv = (px - M(IM)) / M(IS)
print("scaled", sc.tolist(), "\\nz imagenet", z_im.tolist(), "\\nz ours    ", z_ours.tolist())
print("z without /255:", z_nodiv.tolist())
assert close(sc, [0.3765, 0.549, 0.2275]) and close(z_im, [-0.474, 0.415, -0.794], 0.0011)   # lesson 11.5
assert close(z_ours, [0.159, 1.234, -1.565], 0.0011) and close(z_nodiv, [417.1, 623.0, 256.0], 0.06)
assert close((z_ours - z_im).abs(), [0.633, 0.819, 0.771], 0.0011)
""")
n.code("""
g = torch.Generator().manual_seed(11)
img = torch.randint(30, 226, (3, 4, 4), generator=g)
img[0] = torch.tensor([[96, 104, 90, 80], [100, 110, 96, 84], [120, 130, 110, 100], [140, 150, 128, 118]])
img[1] = torch.tensor([[140, 150, 138, 126], [146, 156, 142, 130], [160, 170, 150, 140], [176, 184, 166, 154]])
img[2] = torch.tensor([[58, 60, 52, 46], [60, 64, 56, 50], [70, 76, 66, 60], [84, 90, 76, 70]])
torch.manual_seed(5); stem = nn.Conv2d(3, 2, 2, stride=2).eval()    # a stand-in stem with random weights
V = lambda v: torch.tensor(v).view(3, 1, 1); x01 = img.float() / 255
run = lambda t: stem(t[None])[0].detach()
ok = run((x01 - V(IM)) / V(IS))
bad = {"no_norm": run(x01), "no_div": run((img.float() - V(IM)) / V(IS)), "raw": run(img.float()),
       "ours": run((x01 - V(OM)) / V(OS)), "bgr": run((x01.flip(0) - V(IM)) / V(IS))}
""")
n.code("""
mad = {k: round(float((o - ok).abs().mean()), 3) for k, o in bad.items()}
print("mean |output - correct output|:", mad, "| mean |correct output|", round(float(ok.abs().mean()), 3))
assert mad == {"no_norm": 0.231, "no_div": 204.343, "raw": 46.419, "ours": 0.283, "bgr": 0.18}   # lesson 11.5
assert mad["no_div"] > mad["raw"] > mad["ours"] > mad["no_norm"] > mad["bgr"] > 0
assert close(ok[0], [[0.01, -0.04], [0.32, 0.2]]) and round(float(ok.abs().mean()), 3) == 0.12
""")
n.code("""
print("pixels:", 64 * 64, "->", 236 * 236, "resized ->", 224 * 224, "cropped | dropped", 236**2 - 224**2,
      f"= {(236**2 - 224**2) / 236**2 * 100:.1f} %")
assert 236**2 == 55_696 and 236**2 - 224**2 == 5520 and round(5520 / 55_696 * 100, 1) == 9.9   # lesson 11.5
assert (236 - 224) // 2 == 6 and round(236 / 64, 4) == 3.6875 and 224**2 / 64**2 == 12.25
up = F.interpolate(torch.tensor([[[100.0, 200.0]]]), size=4, mode="linear", align_corners=False)
print("bilinear 1-d, [100, 200] -> 4 values:", up.flatten().tolist())
assert up.flatten().tolist() == [100.0, 125.0, 175.0, 200.0]                  # lesson 11.5
assert [m64[-1][1] ** 2, m224[-1][1] ** 2] == [4, 49]                         # 2x2 = 4 positions, 7x7 = 49
""")
n.code("""
z_bgr = (px.flip(0) / 255 - M(IM)) / M(IS)
print("BGR z", z_bgr.tolist(), "| red shift", round(float(z_bgr[0] - z_im[0]), 3))
assert close(z_bgr, [-1.125, 0.415, -0.131], 0.0011) and round(float(z_bgr[0] - z_im[0]), 3) == -0.651   # 11.5
assert round(float(z_bgr[2] - z_im[2]), 3) == 0.662
try:
    stem(torch.zeros(1, 3, 4, 4, dtype=torch.uint8)); raised = "no error"
except RuntimeError:
    raised = "RuntimeError"
wrapped = (torch.tensor([200], dtype=torch.uint8) + torch.tensor([100], dtype=torch.uint8)).item()
print("uint8 into a conv:", raised, "| uint8 200 + 100 =", wrapped)
assert raised == "RuntimeError" and wrapped == 44                              # lesson 11.5: loud vs silent
""")
n.code("""
red = 200; s_r = red / 255
print("exercise: red 200 ->", round(s_r, 4), round(s_r - 0.485, 4), round((s_r - 0.485) / 0.229, 2),
      "| without /255:", round((red - 0.485) / 0.229, 1))
assert round(s_r, 4) == 0.7843 and round(s_r - 0.485, 4) == 0.2993 and round((s_r - 0.485) / 0.229, 2) == 1.31
assert round((red - 0.485) / 0.229, 1) == 871.2                                # lesson 11.5 exercise 2
""")

# ---- 11.6 live ------------------------------------------------------------------------
n.md(r"""
## 11.6 Live: `timm` backbones, ConvNeXt and a self-supervised ViT (DINO family)

`timm` names a model as `architecture.tag`: `convnext_tiny.fb_in1k` is ConvNeXt-tiny with weights trained on ImageNet-1k by Facebook; `vit_small_patch16_224.dino` is a small Vision Transformer (patch 16, 22 million parameters) trained **without labels** by the DINO method (self-distillation), a self-supervised foundation model. `num_classes=0` removes the head and returns the pooled feature vector: 768 numbers for ConvNeXt-tiny, 384 for ViT-small.

`timm.data.resolve_data_config` reads the preprocessing from the model's `pretrained_cfg`: mean, std, interpolation, crop. We apply the same mean and std to our tiles, resized from 64 to the input size.

**Linear probe.** Extract features once (no gradients), then train only $z = W f + b$ with $W\in\mathbb{R}^{10\times d}$: $768\cdot10+10=7{,}690$ parameters for ConvNeXt, $384\cdot10+10=3{,}850$ for ViT-small. The cross-entropy of a probe is the logistic regression of Chapter 5, on features instead of pixels.

**One seed, not a result.** The numbers below come from one seed and a small subset. The measured comparison with 3 seeds is Experiment 11.8.
""")
n.code("""
SIZE = 224 if GPU else 112                                  # T4: the usual 224; CPU: 112 keeps the run short
PER_TR, PER_TE = (216, None) if GPU else (20, 20)           # tiles per class: 10 % of train; all of test (classes differ: 200 to 300), or tiny
def per_class(idx, k, seed=0):
    g, out = torch.Generator().manual_seed(seed), []
    for c in range(10):
        p = idx[Y_all[idx] == c]
        out.append(p[torch.randperm(len(p), generator=g)[:k]])   # k=None keeps the whole class
    return torch.cat(out)
idx_tr, idx_te = per_class(tr, PER_TR), per_class(te, PER_TE)
print("size", SIZE, "| train tiles", len(idx_tr), "| test tiles", len(idx_te))
assert len(idx_tr) == 10 * PER_TR and len(idx_te) == (len(te) if PER_TE is None else 10 * PER_TE)
assert set(idx_tr.tolist()).isdisjoint(idx_te.tolist()) and torch.bincount(Y_all[idx_tr]).min() == PER_TR
""")
n.code("""
cnx = timm.create_model("convnext_tiny.fb_in1k", pretrained=True, num_classes=0)   # about 110 MB the first time
vit = timm.create_model("vit_small_patch16_224.dino", pretrained=True, num_classes=0, img_size=SIZE)
for name, m in [("convnext_tiny.fb_in1k", cnx), ("vit_small_patch16_224.dino", vit)]:
    print(f"{name:28s} params {npar(m):>10,} | features {m.num_features}")
assert cnx.num_features == 768 and vit.num_features == 384 and npar(cnx) == 27_820_128   # = the body of 11.1
assert vit.pretrained_cfg["tag"] == "dino" and cnx.pretrained_cfg["tag"] == "fb_in1k"
""")
n.code("""
cfg = {k: timm.data.resolve_data_config({}, model=m) for k, m in [("convnext", cnx), ("vit", vit)]}
for k, c in cfg.items():
    print(k, {a: c[a] for a in ("input_size", "interpolation", "crop_pct", "mean", "std")})
assert cfg["convnext"]["mean"] == (0.485, 0.456, 0.406) and cfg["convnext"]["std"] == (0.229, 0.224, 0.225)
assert cfg["vit"]["mean"] == cfg["convnext"]["mean"] and cfg["convnext"]["crop_pct"] == 0.875   # same as 11.5
""")
n.code("""
from PIL import Image
tfm = timm.data.create_transform(**cfg["convnext"])        # the full recipe for a PIL image: resize, crop, normalise
print(tfm)
tile = Image.fromarray(X_all[idx_tr[0]].permute(1, 2, 0).numpy())
out = tfm(tile)
print("one tile through the timm transform:", tuple(out.shape), "| mean", round(out.mean().item(), 3))
assert out.shape == (3, 224, 224)
""")
n.code("""
def prep(xu8, c):                                           # a batch: /255, resize to SIZE, normalise
    x = F.interpolate(xu8.float() / 255, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    mean, std = (torch.tensor(c[k], device=x.device).view(1, 3, 1, 1) for k in ("mean", "std"))
    return (x - mean) / std
@torch.no_grad()
def features(model, c, idx, bs=64):
    model.eval().to(DEVICE); out = []
    for i in range(0, len(idx), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=GPU):
            out.append(model(prep(X_all[idx[i:i + bs]].to(DEVICE), c)).float().cpu())
    return torch.cat(out)
x_demo = prep(X_all[idx_tr[:2]], cfg["convnext"])
print("a batch of 2 tiles:", tuple(x_demo.shape), "| mean", round(x_demo.mean().item(), 3))
assert x_demo.shape == (2, 3, SIZE, SIZE)
""")
n.code("""
feats, secs = {}, {}
for k, m in [("convnext", cnx), ("vit", vit)]:
    t0 = time.time()
    feats[k] = (features(m, cfg[k], idx_tr), features(m, cfg[k], idx_te)); secs[k] = time.time() - t0
    shp = (tuple(feats[k][0].shape), tuple(feats[k][1].shape))
    print(f"{k:8s} features train {shp[0]} test {shp[1]} in {secs[k]:.1f} s")
assert feats["convnext"][0].shape == (len(idx_tr), 768) and feats["vit"][1].shape == (len(idx_te), 384)
assert torch.isfinite(feats["convnext"][0]).all() and torch.isfinite(feats["vit"][0]).all()
""")
n.code("""
def train_head(ftr, steps=500, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    head = nn.Linear(ftr.shape[1], 10); y = Y_all[idx_tr]
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        b = torch.randint(0, len(ftr), (min(128, len(ftr)),), generator=g)
        loss = F.cross_entropy(head(ftr[b]), y[b])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return head
def probe(ftr, fte):
    head = train_head(ftr)
    return (head(fte).argmax(1) == Y_all[idx_te]).float().mean().item(), npar(head)
""")
n.code("""
res = {}
for k in ("convnext", "vit"):
    t0 = time.time(); acc, p = probe(*feats[k]); s = time.time() - t0
    res[k] = dict(acc=acc, params=p, seconds=s + secs[k])
    print(f"{k:8s} probe: test accuracy {acc * 100:.2f} % | trainable {p:,} | {s + secs[k]:.1f} s")
assert res["convnext"]["params"] == 7690 and res["vit"]["params"] == 3850         # 768 * 10 + 10 and 384 * 10 + 10
assert min(r["acc"] for r in res.values()) > 0.5, "a probe on pretrained features must beat chance (10 %)"
print("one seed, not a result: the measured curve with 3 seeds is Experiment 11.8")
""")

# ---- 11.7 live ------------------------------------------------------------------------
n.md(r"""
## 11.7 Live: LoRA with PEFT

PEFT's `LoraConfig` does by library what 11.4 did by hand: for every targeted `nn.Linear` it freezes $W$ and adds $A$ ($r\times d_\text{in}$) and $B$ ($d_\text{out}\times r$) with scale $\alpha/r$. Here $r=8$, $\alpha=16$ (scale 2), and the targets are the two Linear layers of every ConvNeXt block, `mlp.fc1` and `mlp.fc2`: 36 layers, $529{,}920$ LoRA numbers. `modules_to_save=["head.fc"]` keeps the new 10-class head trainable: $+7{,}690$, so $537{,}610$ trainable in total (1.93 % of $27{,}827{,}818$). These are the settings of Experiment 11.8.

Because $B=0$, the adapted network gives the same outputs as the base network before the first step (`disable_adapter()` shows it). After training, `merge_and_unload()` folds $\frac{\alpha}{r}BA$ into $W$ and returns a plain `timm` model.

The recipe: AdamW, weight decay 0.05, LoRA numbers at lr $5\cdot10^{-4}$ (they start at zero and are the only new numbers in the body), head at $10^{-3}$, 5 % warm-up then cosine to 0, gradient norm clipped at 1. On the T4: 8 epochs on 10 % of the train tiles (2,160) at 224x224 with fp16; on a CPU: 5 epochs on 200 tiles at 112x112. One seed, not a result.
""")
n.code("""
from peft import LoraConfig, get_peft_model
torch.manual_seed(0)
base = timm.create_model("convnext_tiny.fb_in1k", pretrained=True, num_classes=10)   # new random 768 -> 10 head
x_probe = prep(X_all[idx_tr[:4]], cfg["convnext"]).to(DEVICE)
lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=r".*\\.mlp\\.fc[12]",
                  modules_to_save=["head.fc"])
model = get_peft_model(base, lcfg).to(DEVICE)
model.print_trainable_parameters()
""")
n.code("""
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
lora_n = sum(p.numel() for n_, p in model.named_parameters() if "lora_" in n_)
n_layers = sum(1 for n_, _ in model.named_modules() if n_.endswith("lora_A"))
print("trainable", f"{trainable:,}", "| LoRA only", f"{lora_n:,}", "| adapted Linear layers", n_layers)
print("all parameters", f"{npar(model):,}", "(PEFT keeps a frozen copy of the original head)")
assert n_layers == 36 and lora_n == 529_920 and trainable == 537_610                  # lessons 11.4 and 11.8
assert npar(model) == 27_827_818 + 529_920 + 7690
""")
n.code("""
model.eval()
with torch.no_grad():
    y_lora = model(x_probe)
    with model.disable_adapter():
        y_base = model(x_probe)
print("max |adapted - base| at step 0:", (y_lora - y_base).abs().max().item(), "(B is zero)")
assert torch.allclose(y_lora, y_base, atol=1e-6)                                      # lesson 11.4: B starts at 0
assert sum(p.abs().sum().item() for n_, p in model.named_parameters() if "lora_B" in n_) == 0.0
""")
n.code("""
EPOCHS, BATCH = (8, 128) if GPU else (5, 32)
lora_p = [p for n_, p in model.named_parameters() if "lora_" in n_]
head_p = [p for n_, p in model.named_parameters() if p.requires_grad and "lora_" not in n_]
opt = torch.optim.AdamW([{"params": lora_p, "lr": 5e-4}, {"params": head_p, "lr": 1e-3}], weight_decay=0.05)
steps_per_epoch = len(idx_tr) // BATCH; total = EPOCHS * steps_per_epoch; warm = max(1, int(0.05 * total))
lam = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
scaler = torch.amp.GradScaler("cuda", enabled=GPU)
print("epochs", EPOCHS, "| batch", BATCH, "| steps", total, "| tensors per group", [len(g["params"]) for g in opt.param_groups])
assert len(lora_p) == 72 and sum(p.numel() for p in lora_p + head_p) == 537_610 and total >= 5
""")
n.code("""
def step(b):
    with torch.autocast("cuda", dtype=torch.float16, enabled=GPU):
        out = model(prep(X_all[b].to(DEVICE), cfg["convnext"]))
        loss = F.cross_entropy(out, Y_all[b].to(DEVICE))
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(lora_p + head_p, 1.0)
    scaler.step(opt); scaler.update(); sched.step()
    return loss.item()
def fit():
    g = torch.Generator().manual_seed(0); model.train(); t0 = time.time()
    for ep in range(EPOCHS):
        order = idx_tr[torch.randperm(len(idx_tr), generator=g)]
        for i in range(steps_per_epoch):
            loss = step(order[i * BATCH:(i + 1) * BATCH])
        print(f"epoch {ep + 1}/{EPOCHS} loss {loss:.3f} ({time.time() - t0:.0f} s)")
    return time.time() - t0
""")
n.code("""
if GPU:
    torch.cuda.reset_peak_memory_stats()
train_s = fit()
peak = f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB" if GPU else "n/a on CPU"
print("LoRA training:", f"{train_s:.1f} s", "| peak GPU memory", peak)
assert math.isfinite(train_s)
""")
n.code("""
@torch.no_grad()
def test_acc(m):
    m.eval(); right = 0
    for i in range(0, len(idx_te), 64):
        b = idx_te[i:i + 64]
        with torch.autocast("cuda", dtype=torch.float16, enabled=GPU):
            pred = m(prep(X_all[b].to(DEVICE), cfg["convnext"])).argmax(1).cpu()
        right += (pred == Y_all[b]).sum().item()
    return right / len(idx_te)
acc_lora = test_acc(model); rp = res["convnext"]
print(f"LoRA r8 + head: accuracy {acc_lora * 100:.2f} %, trainable {trainable:,}, {train_s:.0f} s")
a, q, sec = rp["acc"] * 100, rp["params"], rp["seconds"]
print(f"probe (11.6)  : accuracy {a:.2f} %, trainable {q:,}, {sec:.0f} s")
assert acc_lora > 0.5, "LoRA must beat chance (10 %) by far"
""")
n.code("""
merged = model.merge_and_unload()
acc_merged = test_acc(merged)
print("after merge_and_unload: plain timm model,", f"{npar(merged):,}", "parameters | test accuracy",
      f"{acc_merged * 100:.2f} %")
assert npar(merged) == 27_827_818                          # same size as the base model: no extra layer
assert abs(acc_merged - acc_lora) <= 0.01                  # same predictions up to rounding
print("one seed, not a result. Which one is better, and by how much, is Experiment 11.8.")
""")

# ---- close ----------------------------------------------------------------------------
n.md(r"""
## What the experiments measured: 11.8 and 11.9

`../experiments/e11_8.ipynb` runs the real comparison on `convnext_tiny` (torchvision `IMAGENET1K_V1` weights) on a Colab T4, on stratified 1 %, 10 % and 100 % of the 21,600 train tiles, with the same settings as 11.7. Test accuracy in %, the mean over 3 seeds at 1 % and 10 %, **n = 1** at 100 %:

| method | trainable parameters | 1 % | 10 % | 100 % |
|---|---|---|---|---|
| probe | 7,690 | 90.42 | 95.63 | 96.22 |
| partial (last stage + head) | 14,297,098 | 91.95 | 95.64 | 98.07 |
| LoRA r8 + head | 537,610 | 93.95 | 96.88 | 98.78 |
| full fine-tune | 27,827,818 | 95.07 | 97.84 | 99.00 |

Source: `e_runs/e11_8_results.json`. **Full fine-tuning won at every size.** The case for the probe and LoRA is cost, not accuracy: the probe trains 7,690 numbers, and on a Colab T4 (batch 64, 224x224, fp32, `e_runs/e12_results.json`) the peak memory is 6,715 MiB for LoRA r8 against 7,606 MiB for full fine-tuning (11.7 % less), and 1,407 MiB for the probe. LoRA beats the probe at every size and the partial recipe at 1 % and 10 %. **Rung 6 of the accuracy ladder is the full fine-tune at 100 %: 99.00 %, n = 1** (no interval); Experiment 11.9 prints the whole ladder, rungs 1 to 6. The numbers of 11.6 and 11.7 in this notebook are one seed on a subset and are not comparable with that table.
""")
n.code("""
CURVE = {"probe": (90.42, 95.63, 96.22), "partial": (91.95, 95.64, 98.07),              # e_runs/e11_8_results.json
         "LoRA r8": (93.95, 96.88, 98.78), "full": (95.07, 97.84, 99.00)}               # 1 %, 10 %, 100 % of train
for size, label in enumerate(["1 %", "10 %", "100 %"]):
    best = max(CURVE, key=lambda k: CURVE[k][size])
    print(label, "winner:", best, CURVE[best][size])
    assert best == "full"                                                               # full wins at every size
assert CURVE["full"][2] == 99.00 and all(CURVE["LoRA r8"][i] > CURVE["probe"][i] for i in range(3))   # rung 6
print("memory cut of LoRA r8 vs full:", round((7606.1 - 6715.4) / 7606.1 * 100, 1), "%")
assert round((7606.1 - 6715.4) / 7606.1 * 100, 1) == 11.7
""")
n.code("""
total_s = time.time() - T_NB
print(f"Notebook runtime: {total_s:.1f} s ({total_s / 60:.1f} min) on {DEVICE}")
""")

n.save(Path(__file__).resolve().parents[1] / "ch11" / "ch11.ipynb")
print("cells:", len(n.cells))
