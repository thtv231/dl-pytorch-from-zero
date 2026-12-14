"""Source of repo/ch09/ch09.ipynb — Chapter 9: CNNs from ResNet to ConvNeXt (flatten, convolution, stride and padding, channels, pooling, residual, ConvNeXt block, three nets live). Build: py -3.12 repo/_src/ch09.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md("""
# Chapter 9: Convolutional networks, from one 5x5 grid to ResNet and ConvNeXt on EuroSAT

Every lesson of this chapter has one small example whose numbers you can check on paper or in a few seconds of code. This notebook recomputes them, one section per lesson, and `assert`s that they match what the lesson showed. Each section opens with a short theory cell (the idea, the formula, the hand calculation), then the code.

- 9.1 Why flattening throws space away: a 5x5 grid, the 12,288 numbers of a tile, one shared detector.
- 9.2 Convolution by hand, then `F.conv2d` and `nn.Conv2d`, on the 5x5 grid and on one real tile.
- 9.3 Stride, padding and the output size formula.
- 9.4 Channels and parameter counts: a 24,234-weight CNN against the 3.1 million weight MLP.
- 9.5 Pooling and the receptive field, measured with autograd.
- 9.6 The residual block: why the first layer's gradient survives 32 layers.
- 9.7 The ConvNeXt block, taken from the `torchwheel` code.
- 9.8 Live: `SmallCNN`, `ResNetMini` and `ConvNeXtMini` side by side on a small EuroSAT subset, on your CPU.

Sections 9.1 to 9.7 use a toy grid and EuroSAT tiles and take about a minute on one CPU thread. Section 9.8 trains three networks on a small subset and takes a few minutes. EuroSAT is downloaded if it is missing.
""")
n.code("""
import sys, os, math, time, itertools
from pathlib import Path

ON_COLAB = "google.colab" in sys.modules
TW = Path("..") / "torchwheel_dev"                      # the course package, one folder up from the notebook
if not TW.exists():                                      # Colab starts in /content, not in the notebook folder
    TW = Path("/content/repo/torchwheel_dev")
sys.path.insert(0, str(TW.resolve()))

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)                                 # the lesson numbers were made on 1 thread
T_NB = time.time()
near = lambda a, b, tol=1e-6: abs(a - b) < tol
npar = lambda m: sum(p.numel() for p in m.parameters())
print("torch", torch.__version__)
""")
n.code("""
from torchwheel.data import load_eurosat, find_image_root

NB_DIR = Path("/content/repo/ch09") if ON_COLAB else Path.cwd()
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
X_all, Y_all = load_eurosat(DATA_DIR, cache=CACHE)       # all 27,000 tiles, uint8, N x 3 x 64 x 64
IMG_ROOT = find_image_root(DATA_DIR)
print("tiles", tuple(X_all.shape), X_all.dtype, "| labels", tuple(Y_all.shape))
assert X_all.shape == (27000, 3, 64, 64) and X_all.dtype == torch.uint8
""")

# ---- 9.1 ----------------------------------------------------------------------------
n.md(r"""
## 9.1 Why flattening throws space away

An MLP reads a picture as one long vector. For an $n \times n$ grid, pixel $(r, c)$ goes to position $i = n\,r + c$, and back: $r, c = \operatorname{divmod}(i, n)$. Two pixels that touch in the grid are $1$ apart (same row) or $n$ apart (one row down) in the vector, and the last pixel of a row sits next to the first pixel of the next row without being its neighbour: that is a **false neighbour**.

The chapter toy: a $5 \times 5$ grid, dark field ($0$), bright stripe ($9$) in columns 4 and 5. Pixel $(2,3)$ is index $5 \cdot 2 + 3 = 13$ and the pixel below it is $5 \cdot 3 + 3 = 18$. In the vector there are $24$ adjacent pairs, $20$ of them real neighbours and $4$ false ones: $(4,5), (9,10), (14,15), (19,20)$. Shift the stripe one column left and $10$ of the $25$ numbers change, yet it is the same picture, moved.

The cost of ignoring space, for one EuroSAT tile ($3 \times 64 \times 64$):

$$\underbrace{64 \cdot 64 \cdot 3}_{\text{dense unit}} = 12288 \text{ weights} \qquad \underbrace{3 \cdot 3 \cdot 3}_{\text{one detector}} = 27 \text{ weights, shared by all } 62 \cdot 62 = 3844 \text{ positions}$$

An untied local detector at every position would need $3844 \cdot 27 = 103{,}788$ weights; one shared detector needs $27$.
""")
n.code("""
TOY = [[0, 0, 0, 9, 9] for _ in range(5)]
G = torch.tensor(TOY)
flat = G.flatten()
assert flat.tolist() == [0, 0, 0, 9, 9] * 5
assert divmod(13, 5) == (2, 3) and 5 * 2 + 3 == 13 and 5 * 3 + 3 == 18 and int(flat[13]) == 9
adj = [(i, i + 1) for i in range(24)]                    # neighbours in the vector
false_nb = [(a, b) for a, b in adj if a // 5 != b // 5]  # different rows in the grid
print("adjacent pairs", len(adj), "| false neighbours", false_nb)
# lesson 9.1 shows 24 adjacent pairs in the vector, 4 of them false neighbours
assert len(adj) == 24 and false_nb == [(4, 5), (9, 10), (14, 15), (19, 20)]
""")
n.code("""
SH = torch.roll(G, -1, 1)
SH[:, 4] = 0                                             # the stripe moves one column to the left
changed = (SH.flatten() != flat).nonzero().flatten().tolist()
print("shifted grid row:", SH[0].tolist(), "| numbers that change:", len(changed), changed)
# lesson 9.1 shows 10 of the 25 numbers change, at 2, 4, 7, 9, 12, 14, 17, 19, 22, 24
assert SH.tolist() == [[0, 0, 9, 9, 0]] * 5
assert changed == [2, 4, 7, 9, 12, 14, 17, 19, 22, 24]
""")
n.code("""
dense_unit, det3 = 64 * 64 * 3, 3 * 3 * 3
positions = (64 - 2) * (64 - 2)
mlp_first = dense_unit * 256 + 256
print("dense unit", dense_unit, "| detector", det3, "| positions", positions)
print("untied at every position", positions * det3, "| shared", det3)
# lesson 9.1 shows 12,288 vs 27 weights, 3844 positions, 103,788 untied, and 3,148,554 in the MLP
assert (dense_unit, det3, positions) == (12288, 27, 3844)
assert positions * det3 == 103788 and round(dense_unit / det3, 1) == 455.1
assert mlp_first == 3145984 and mlp_first + 256 * 10 + 10 == 3148554
assert 5 * 5 * 3 == 75 and 32 * 32 * 3 == 3072           # exercise 2: a 5x5 detector vs a 32x32x3 dense unit
""")
n.md(r"""
**Shuffle the pixels of every tile in the same way.** A real test of "does the MLP know where things are?": draw one fixed permutation of the $4096$ pixel positions, apply it to every tile (the same one for the three channels), and the picture becomes noise to a human. For an MLP nothing changes in principle: shuffling the inputs is the same as shuffling the **columns** of the first weight matrix, $\,x_{\pi} W_{\pi}^{\top} = x W^{\top}$. The lesson trained 3 seeds of the MLP 12288-256-10 on both versions: validation accuracy $0.432$ on normal tiles against $0.415$ on shuffled tiles. Those runs take 35 s each, so this notebook checks the two exact facts instead: almost no pixel keeps a neighbour, and the column shuffle gives identical outputs.
""")
n.code("""
g_ = torch.Generator().manual_seed(123)
perm_all = torch.randperm(len(Y_all), generator=g_)
pick = lambda k, off: torch.cat([perm_all[Y_all[perm_all] == c][off:off + k] for c in range(10)])
TR, VA = pick(100, 0), pick(100, 300)                    # 1000 + 1000 tiles, disjoint
assert len(TR) == 1000 and len(VA) == 1000 and not set(TR.tolist()) & set(VA.tolist())

PERM = torch.randperm(4096, generator=torch.Generator().manual_seed(7))
shuffle = lambda x: x.reshape(len(x), 3, 4096)[:, :, PERM].reshape(len(x), 3, 64, 64)
inv = torch.empty_like(PERM); inv[PERM] = torch.arange(4096)     # where pixel p lands
pos = lambda p: (int(p) // 64, int(p) % 64)
kept = sum(abs(pos(inv[r * 64 + c])[0] - pos(inv[r * 64 + c + 1])[0])
           + abs(pos(inv[r * 64 + c])[1] - pos(inv[r * 64 + c + 1])[1]) == 1
           for r in range(64) for c in range(63))
print(f"horizontal neighbours still adjacent after the shuffle: {kept} of {64 * 63}")
# lesson 9.1 shows 0.1 % of the horizontal pairs are still adjacent (6 of 4032)
assert round(100 * kept / (64 * 63), 1) == 0.1 and kept / (64 * 63) < 0.01
""")
n.code("""
mean = X_all[TR].float().div(255).mean((0, 2, 3)); std = X_all[TR].float().div(255).std((0, 2, 3))
norm = lambda x: (x.float().div(255) - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
torch.manual_seed(0)
W1 = torch.randn(256, 12288)
xs_ = norm(X_all[TR[:8]]).flatten(1)
xp_ = norm(shuffle(X_all[TR[:8]])).flatten(1)
cols = torch.arange(12288).view(3, 4096)[:, PERM].flatten()
Wp = W1[:, cols]                                         # the same shuffle applied to the weight columns
diff = float((xp_ @ Wp.T - xs_ @ W1.T).abs().max())
print("max |difference| between the two first-layer outputs:", diff)
# lesson 9.1 shows the column shuffle reproduces the outputs (max difference 0.0003, below 1e-3)
assert torch.equal(xp_, xs_[:, cols]) and diff < 1e-3
""")
n.md(r"""
**Where does the accuracy come from, then?** Not from position at all, mostly from colour: six numbers per tile (mean and standard deviation of each channel) feed a tiny network $6 \to 64 \to 10$ with no spatial information whatsoever. The lesson found validation accuracy $0.714, 0.726, 0.725$ for seeds $0, 1, 2$, mean $0.722$, better than the MLP on all $12288$ pixels ($0.432$). A good model must use space *and* not waste weights on it. Check it:
""")
n.code("""
def feat(idx):
    x = X_all[idx].float().div(255)
    return torch.cat([x.mean((2, 3)), x.std((2, 3))], 1)
FT, FV = feat(TR), feat(VA)
fm, fs = FT.mean(0), FT.std(0)
FT, FV = (FT - fm) / fs, (FV - fm) / fs

col = []
for sd in (0, 1, 2):
    torch.manual_seed(sd)
    net = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad(); F.cross_entropy(net(FT), Y_all[TR]).backward(); opt.step()
    with torch.no_grad():
        col.append((net(FV).argmax(1) == Y_all[VA]).float().mean().item())
print("colour-only validation accuracy:", [round(v, 3) for v in col], "mean", round(sum(col) / 3, 3))

# lesson 9.1 shows 0.714, 0.726, 0.725 and mean 0.722 for seeds 0, 1, 2
assert [f"{v:.3f}" for v in col] == ["0.714", "0.726", "0.725"] and f"{sum(col) / 3:.3f}" == "0.722"
""")

# ---- 9.2 ----------------------------------------------------------------------------
n.md(r"""
## 9.2 Convolution by hand

A convolution layer slides one small kernel $K$ over the image and, at every position, multiplies the window with the kernel and adds up (cross-correlation, what PyTorch computes and calls convolution):

$$M[i,j] = b + \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} K[u,v]\; X[i+u,\, j+v]$$

The vertical-edge kernel $K = \begin{pmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{pmatrix}$ on the toy grid, bias $0$. Window at $(0,0)$ is all zeros: $M[0,0] = 0$. Window at $(0,1)$ has $9$ in its right column: $3 \cdot 9 \cdot (+1) = 27$. Window at $(0,2)$ has $9$s in its two right columns: $-0 + 0 + 9 \cdot 3 \cdot 1 = 27$. So every row of the map is $[0, 27, 27]$, and a $5 \times 5$ input with a $3 \times 3$ kernel gives $5 - 3 + 1 = 3$ outputs per side.

Parameters: the kernel has $9$ weights and $1$ bias $= 10$ numbers for all $9$ positions; a dense layer from $25$ to $9$ numbers has $25 \cdot 9 + 9 = 234$.
""")
n.code("""
Xg = torch.tensor([[0, 0, 0, 9, 9]] * 5, dtype=torch.float32)
Kv = torch.tensor([[-1, 0, 1]] * 3, dtype=torch.float32)

def by_hand(x, k, b=0.0):
    kh, kw = k.shape
    out = torch.zeros(x.shape[0] - kh + 1, x.shape[1] - kw + 1)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (x[i:i + kh, j:j + kw] * k).sum() + b
    return out

M = by_hand(Xg, Kv)
x4, w4 = Xg.reshape(1, 1, 5, 5), Kv.reshape(1, 1, 3, 3)
print(M.tolist())
""")
n.code("""
conv = nn.Conv2d(1, 1, 3)
with torch.no_grad():
    conv.weight.copy_(w4); conv.bias.zero_()
# lesson 9.2 shows the 3x3 map [[0, 27, 27]] x 3, the same by F.conv2d and nn.Conv2d
assert M.tolist() == [[0, 27, 27]] * 3
assert torch.equal(F.conv2d(x4, w4)[0, 0], M) and torch.equal(conv(x4)[0, 0], M)
assert conv.weight.shape == (1, 1, 3, 3) and npar(conv) == 10
assert npar(nn.Linear(25, 9)) == 234
""")
n.code("""
for j in (0, 1, 2):
    win = Xg[0:3, j:j + 3]
    print(f"window at (0,{j}): sum of products =", float((win * Kv).sum()))
    assert float((win * Kv).sum()) == float(M[0, j]) == [0.0, 27.0, 27.0][j]
Kfl = Kv.flip(0, 1)                                      # flipped kernel: the sign of the answer flips
assert torch.equal(by_hand(Xg, Kfl), -M) and Kfl.tolist() == [[1, 0, -1]] * 3
print("flipped kernel:", by_hand(Xg, Kfl)[0].tolist())
""")
n.code("""
Kh = Kv.T.contiguous()                                   # horizontal-edge kernel
Mh = by_hand(Xg, Kh)
Kb = torch.full((3, 3), 1 / 9)                           # box blur
Mb = by_hand(Xg, Kb)
Xt = Xg.T.contiguous()                                   # the stripe at the bottom
Mht = F.conv2d(Xt.reshape(1, 1, 5, 5), Kh.reshape(1, 1, 3, 3))[0, 0]
print("horizontal edge on the vertical stripe:", Mh.abs().sum().item(), "| blur row:", Mb[0].tolist())

# lesson 9.2 shows: the horizontal kernel sees nothing (0), the blur row [0, 3, 6], and on the
# transposed grid the horizontal kernel finds the edge, [[0,0,0],[27,27,27],[27,27,27]]
assert Mh.abs().sum() == 0 and [round(v, 4) for v in Mb[0].tolist()] == [0.0, 3.0, 6.0]
assert torch.allclose(Mb, F.conv2d(x4, Kb.reshape(1, 1, 3, 3))[0, 0], atol=1e-6)
assert Mht.tolist() == [[0, 0, 0], [27, 27, 27], [27, 27, 27]] and torch.equal(Mht, M.T)
assert F.conv2d(Xt.reshape(1, 1, 5, 5), w4)[0, 0].abs().sum() == 0
""")
n.md(r"""
**One real tile.** `Highway_1.jpg` of EuroSAT, in grey levels, $64 \times 64$, same vertical-edge kernel. The output is $64 - 3 + 1 = 62$ per side, $62 \cdot 62 = 3844$ positions and $3844 \cdot 9 = 34{,}596$ multiplications. A dense layer from $4096$ to $3844$ numbers would need $64 \cdot 64 \cdot 62 \cdot 62 = 15{,}745{,}024$ weights; the convolution uses $10$.
""")
n.code("""
import numpy as np
from PIL import Image
im = Image.open(IMG_ROOT / "Highway" / "Highway_1.jpg").convert("L")
g = torch.tensor(np.asarray(im), dtype=torch.float32)
fm = F.conv2d(g.reshape(1, 1, 64, 64), w4)[0, 0]
print("tile", tuple(g.shape), "-> map", tuple(fm.shape), "| min", float(fm.min()), "max", float(fm.max()))
# lesson 9.2 shows the 62 x 62 map of Highway_1 with minimum -272 and maximum 348
assert fm.shape == (62, 62) and float(fm.min()) == -272.0 and float(fm.max()) == 348.0
assert torch.equal(by_hand(g[:10, :10], Kv), fm[:8, :8])    # the 8 x 8 corner, by hand
assert 62 * 62 == 3844 and 62 * 62 * 9 == 34596 and 64 * 64 * 62 * 62 == 15745024
""")
n.code("""
P = torch.tensor([[1, 2, 4], [2, 2, 5], [0, 3, 6]], dtype=torch.float32)     # exercise 1
Xm = Xg.flip(1)                                          # exercise 2: the stripe on the left
Mm = F.conv2d(Xm.reshape(1, 1, 5, 5), w4)[0, 0]
print("exercise 1:", float((P * Kv).sum()), "| exercise 2 first row:", Mm[0].tolist())
# lesson 9.2 shows 12 for the patch (right column 15 minus left column 3) and [-27, -27, 0] per row
assert float((P * Kv).sum()) == 12.0 == 15.0 - 3.0 and float(F.conv2d(P.reshape(1, 1, 3, 3), w4)) == 12.0
assert Mm.tolist() == [[-27, -27, 0]] * 3 and torch.equal(Mm, by_hand(Xm, Kv))
""")

# ---- 9.3 ----------------------------------------------------------------------------
n.md(r"""
## 9.3 Stride, padding and the output size formula

Padding $p$ adds a frame of zeros around the input, stride $s$ moves the window $s$ pixels at a time. The output side is

$$o = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$$

Toy, $n = 5$, $k = 3$: $p=0, s=1$ gives $(5 - 3)/1 + 1 = 3$; $p=1, s=1$ gives $(5 + 2 - 3)/1 + 1 = 5$ ("same" size); $p=0, s=2$ gives $2/2 + 1 = 2$; $p=1, s=2$ gives $4/2 + 1 = 3$. When the division is not exact, the floor drops the last partial window: $n=64$, $k=3$, $p=0$, $s=2$ gives $\lfloor 61/2 \rfloor + 1 = 31$ and the last pixel column never enters any window ($64 \cdot 64 - 63 \cdot 63 = 127$ pixels are never read).

Stride 2 divides the number of positions by $4$ and so the multiplications too: per channel, $64 \times 64$ with $k=3,p=1$: $4096 \cdot 9 = 36{,}864$; with $s=2$: $1024 \cdot 9 = 9216$. The parameters stay at $10$.
""")
n.code("""
def out_size(n_, k, p, s):
    return (n_ + 2 * p - k) // s + 1

def by_hand_ps(x, k, p=0, s=1):
    xp = F.pad(x, (p, p, p, p)) if p else x
    oh, ow = (xp.shape[0] - k.shape[0]) // s + 1, (xp.shape[1] - k.shape[1]) // s + 1
    out = torch.zeros(oh, ow)
    for i in range(oh):
        for j in range(ow):
            out[i, j] = (xp[i * s:i * s + 3, j * s:j * s + 3] * k).sum()
    return out

M10, M02, M12 = by_hand_ps(Xg, Kv, p=1), by_hand_ps(Xg, Kv, s=2), by_hand_ps(Xg, Kv, p=1, s=2)
print("padding 1:", M10.tolist())
print("stride 2:", M02.tolist(), "| both:", M12.tolist())
""")
n.code("""
# lesson 9.3 shows the four toy maps: 3x3 (p0 s1), 5x5 (p1 s1), 2x2 (p0 s2) and 3x3 (p1 s2)
assert M10.tolist() == [[0, 0, 18, 18, -18], [0, 0, 27, 27, -27], [0, 0, 27, 27, -27],
                        [0, 0, 27, 27, -27], [0, 0, 18, 18, -18]]
assert M02.tolist() == [[0, 27], [0, 27]] and M12.tolist() == [[0, 18, -18], [0, 27, -27], [0, 18, -18]]
assert torch.equal(M10, F.conv2d(x4, w4, padding=1)[0, 0]) and torch.equal(M10, F.conv2d(x4, w4, padding="same")[0, 0])
assert torch.equal(M02, F.conv2d(x4, w4, stride=2)[0, 0]) and torch.equal(M12, F.conv2d(x4, w4, stride=2, padding=1)[0, 0])
assert torch.equal(M10[1:4, 1:4], M) and torch.equal(M12, M10[::2, ::2])

try:
    nn.Conv2d(1, 1, 3, stride=2, padding="same")
    same_stride_error = False
except ValueError:
    same_stride_error = True
assert same_stride_error                                 # 'same' only works with stride 1
""")
n.code("""
Xp = F.pad(Xg, (1, 1, 1, 1))
win = lambda i, j: Xp[i:i + 3, j:j + 3]
print("M10[2,4] =", float((win(2, 4) * Kv).sum()), "| M10[0,4] =", float((win(0, 4) * Kv).sum()))
# lesson 9.3 shows the edge windows of the padded grid: -27 at (2,4) and -18 at (0,4), 18 at (0,2)
assert float((win(2, 4) * Kv).sum()) == -27.0 == float(M10[2, 4])
assert float((win(0, 4) * Kv).sum()) == -18.0 == float(M10[0, 4]) and float((win(0, 2) * Kv).sum()) == 18.0
assert Xp.shape == (7, 7) and float((win(0, 0) * Kv).sum()) == 0.0
""")
n.code("""
def coverage(n_, k, p, s):                               # how many windows read each pixel (autograd)
    x = torch.ones(1, 1, n_, n_, requires_grad=True)
    F.conv2d(x, torch.ones(1, 1, k, k), stride=s, padding=p).sum().backward()
    return x.grad[0, 0]

cv0, cv1 = coverage(5, 3, 0, 1), coverage(5, 3, 1, 1)
print("windows per pixel, no padding, row 2:", cv0[2].tolist())
# lesson 9.3 shows the corner pixel is read once without padding, the centre 9 times, and 4 / 9 with padding
assert cv0.tolist() == [[1, 2, 3, 2, 1], [2, 4, 6, 4, 2], [3, 6, 9, 6, 3],
                        [2, 4, 6, 4, 2], [1, 2, 3, 2, 1]]
assert cv1.tolist() == [[4, 6, 6, 6, 4], [6, 9, 9, 9, 6], [6, 9, 9, 9, 6],
                        [6, 9, 9, 9, 6], [4, 6, 6, 6, 4]]
""")
n.code("""
s0, s1, h0, h1 = [64], [64], torch.zeros(1, 1, 64, 64), torch.zeros(1, 1, 64, 64)
stack0 = [nn.Conv2d(1, 1, 3) for _ in range(10)]
stack1 = [nn.Conv2d(1, 1, 3, padding=1) for _ in range(10)]
for l0, l1 in zip(stack0, stack1):
    h0, h1 = l0(h0), l1(h1)
    s0.append(h0.shape[-1]); s1.append(h1.shape[-1])
print("ten 3x3 convs, no padding:", s0, "| padding 1:", s1[-1])
# lesson 9.3 shows ten unpadded 3x3 convolutions shrink 64 to 44, padding 1 keeps 64
assert s0 == [64 - 2 * i for i in range(11)] and s0[-1] == 44 and s1 == [64] * 11
""")
n.code("""
def tsize(n_, k, p, s, ci=1, co=2):
    return nn.Conv2d(ci, co, k, stride=s, padding=p)(torch.zeros(1, ci, n_, n_)).shape[-1]
toy = [(5, 3, 0, 1, 3), (5, 3, 1, 1, 5), (5, 3, 0, 2, 2), (5, 3, 1, 2, 3)]
tile = [(64, 3, 1, 1, 64), (64, 3, 1, 2, 32), (64, 7, 3, 2, 32), (64, 4, 0, 4, 16)]
for n_, k, p, s, want in toy:
    assert out_size(n_, k, p, s) == tsize(n_, k, p, s) == want
for n_, k, p, s, want in tile:
    assert out_size(n_, k, p, s) == tsize(n_, k, p, s, 3, 8) == want
print("same size 64, halving 32, ResNet-style stem (7,3,2) 32, ConvNeXt-style stem (4,0,4) 16")
# lesson 9.3 shows the table of 8 cases, including the two stems and (63 / 2 = 31.5) -> 32
assert (64 + 2 * 3 - 7) / 2 == 31.5 and (64 - 4) / 4 == 15.0 and nn.MaxPool2d(2, 2)(torch.zeros(1, 1, 64, 64)).shape[-1] == 32
""")
n.code("""
fl = out_size(64, 3, 0, 2)
cvf = coverage(64, 3, 0, 2)
never = int((cvf == 0).sum())
print("floor case: output", fl, "| pixels never read:", never)
# lesson 9.3 shows 61 / 2 = 30.5 floors to 30, so 31 outputs, and 127 pixels never read
assert fl == 31 == tsize(64, 3, 0, 2) and (64 - 3) / 2 == 30.5 and never == 64 * 64 - 63 * 63 == 127
assert (cvf[:, 63] == 0).all() and (cvf[63, :] == 0).all() and (coverage(5, 3, 0, 2) > 0).all()
""")
n.code("""
mults = lambda n_, k, p, s: out_size(n_, k, p, s) ** 2 * k * k
print("multiplications per channel, stride 1:", mults(64, 3, 1, 1), "| stride 2:", mults(64, 3, 1, 2))
# lesson 9.3 shows 36,864 against 9216: stride 2 costs a quarter, the 10 parameters stay
assert (mults(64, 3, 1, 1), mults(64, 3, 1, 2)) == (36864, 9216) and mults(64, 3, 1, 1) == 4 * mults(64, 3, 1, 2)
assert npar(nn.Conv2d(1, 1, 3, padding=1)) == npar(nn.Conv2d(1, 1, 3, stride=2, padding=1)) == 10
assert [5 * 5 * 9, 3 * 3 * 9, 3 * 3 * 9, 2 * 2 * 9] == [225, 81, 81, 36]      # toy costs, p1s1 p1s2 p0s1 p0s2 (as shown)
# exercises: 28 / k5 / p1 / s2 -> 13 ; 32 / k5 / s1 -> p = 0, 1, 2, 3 gives 28, 30, 32, 34 (same: p = 2)
assert out_size(28, 5, 1, 2) == 13 == tsize(28, 5, 1, 2) and (28 + 2 - 5) / 2 == 12.5
assert [out_size(32, 5, p, 1) for p in range(4)] == [28, 30, 32, 34] and (5 - 1) // 2 == 2
""")

# ---- 9.4 ----------------------------------------------------------------------------
n.md(r"""
## 9.4 Channels and parameter counts

A colour tile has 3 channels, so one detector has a $3 \times 3$ window in **each** channel: $3 \cdot 3 \cdot 3 = 27$ weights and one bias, and it produces one output channel. $C_{\text{out}}$ detectors give $C_{\text{out}}$ output channels:

$$\text{params} = C_{\text{out}} \cdot C_{\text{in}} \cdot k^2 + C_{\text{out}} \qquad \text{weight tensor of shape } (C_{\text{out}}, C_{\text{in}}, k, k)$$

Hand calculation on the RGB toy ($R$ = the stripe on the right, $G$ = a stripe in the last column, $B$ = a bright band at the bottom), one filter with the vertical-edge kernel in each channel and bias $1$, at output $(0,2)$: $27 + 27 + 0 + 1 = 55$. Two filters: $2 \cdot 3 \cdot 9 + 2 = 56$ numbers.

The hook CNN: conv(3 to 16) $= 16 \cdot 27 + 16 = 448$; conv(16 to 32) $= 32 \cdot 144 + 32 = 4640$; conv(32 to 64) $= 64 \cdot 288 + 64 = 18{,}496$; linear $64 \cdot 10 + 10 = 650$; total $24{,}234$, against $3{,}148{,}554$ for the MLP: $130$ times fewer. A $1 \times 1$ convolution mixes channels at one pixel: $C_{\text{out}} C_{\text{in}} + C_{\text{out}}$ numbers.
""")
n.code("""
R = Xg.clone()
Gc = torch.zeros(5, 5); Gc[:, 4] = 9
Bc = torch.zeros(5, 5); Bc[3:, :] = 9
img = torch.stack([R, Gc, Bc]); xi = img.unsqueeze(0)    # (1, 3, 5, 5)
w1 = torch.stack([Kv, Kv, Kv]).unsqueeze(0)              # one filter, 3 x 3 x 3 = 27 weights
out1 = F.conv2d(xi, w1, torch.tensor([1.0]))
sums = [float((img[c, 0:3, 2:5] * Kv).sum()) for c in range(3)]
print("per-channel sums at (0,2):", sums, "| output", float(out1[0, 0, 0, 2]))
# lesson 9.4 shows 27 + 27 + 0 + bias 1 = 55 and the map [[1, 28, 55]] x 3
assert sums == [27.0, 27.0, 0.0] and out1.shape == (1, 1, 3, 3) and w1.numel() == 27
assert out1[0, 0].tolist() == [[1, 28, 55]] * 3
""")
n.code("""
w2 = torch.cat([w1, torch.stack([Kh, Kh, Kh]).unsqueeze(0)])      # two filters: (2, 3, 3, 3)
b2 = torch.tensor([1.0, 0.0])
out2 = F.conv2d(xi, w2, b2)
conv2 = nn.Conv2d(3, 2, 3)
with torch.no_grad():
    conv2.weight.copy_(w2); conv2.bias.copy_(b2)
print("weight", tuple(conv2.weight.shape), "| bias", tuple(conv2.bias.shape), "| numbers", npar(conv2))

# lesson 9.4 shows two filters: weight (2, 3, 3, 3), 54 weights + 2 biases = 56; horizontal filter [0, 27, 27]
assert out2.shape == (1, 2, 3, 3) and torch.equal(conv2(xi), out2) and npar(conv2) == 56 == 2 * 3 * 3 * 3 + 2
assert out2[0, 1].tolist() == [[0, 0, 0], [27, 27, 27], [27, 27, 27]]
""")
n.code("""
cparams = lambda co, ci, k: co * ci * k * k + co
cnn = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
    nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
    nn.Linear(64, 10))
h, rows = torch.zeros(1, 3, 64, 64), []
for name, m in zip(["conv1", "pool1", "conv2", "pool2", "conv3", "gap", "flat", "linear"], cnn):
    h = m(h); rows.append((name, tuple(h.shape[1:]), npar(m)))
    print(f"{name:7s} -> {str(tuple(h.shape[1:])):14s} {npar(m):6d} parameters")
print("total", npar(cnn))
""")
n.code("""
mlp = nn.Sequential(nn.Flatten(), nn.Linear(12288, 256), nn.ReLU(), nn.Linear(256, 10))
# lesson 9.4 shows 448 + 4640 + 18,496 + 650 = 24,234 weights, 130 times fewer than the MLP's 3,148,554
assert [r[2] for r in rows] == [448, 0, 4640, 0, 18496, 0, 0, 650] and npar(cnn) == 24234
assert [r[1] for r in rows][:5] == [(16, 64, 64), (16, 32, 32), (32, 32, 32),
                                    (32, 16, 16), (64, 16, 16)]
assert (cparams(16, 3, 3), cparams(32, 16, 3)) == (448, 4640)
assert (cparams(64, 32, 3), 64 * 10 + 10) == (18496, 650)
assert npar(mlp) == 3148554 and 129.9 < npar(mlp) / npar(cnn) < 130.0 and 0.763 < 18496 / 24234 < 0.764
assert cnn(torch.zeros(1, 3, 128, 128)).shape == (1, 10)   # global average pooling: any picture size
""")
n.code("""
cm = lambda h, w, ci, k, co: h * w * ci * k * k * co
m1, m2, m3 = cm(64, 64, 3, 3, 16), cm(32, 32, 16, 3, 32), cm(16, 16, 32, 3, 64)
cnn_mults, mlp_mults = m1 + m2 + m3 + 640, 12288 * 256 + 256 * 10
print("multiplications:", m1, m2, m3, "| CNN", cnn_mults, "| MLP", mlp_mults, "| ratio", round(cnn_mults / mlp_mults, 2))
# lesson 9.4 shows 1,769,472 + 4,718,592 + 4,718,592 + 640 = 11,207,296 for the CNN against 3,148,288
assert (m1, m2, m3) == (1769472, 4718592, 4718592) and cnn_mults == 11207296 and mlp_mults == 3148288
assert 4096 * 27 * 16 == m1 and 3.5 < cnn_mults / mlp_mults < 3.6
""")
n.code("""
c11 = nn.Conv2d(3, 2, 1)
W11 = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, -1.0]])
with torch.no_grad():
    c11.weight.copy_(W11.reshape(2, 3, 1, 1)); c11.bias.zero_()
o11 = c11(xi)
pa, pb = img[:, 0, 4], img[:, 4, 0]
print("pixel (0,4):", pa.tolist(), "->", o11[0, :, 0, 4].tolist(), "| pixel (4,0):", pb.tolist(), "->", o11[0, :, 4, 0].tolist())

# lesson 9.4 shows the 1x1 conv with 8 numbers: (9, 9, 0) -> (18, 9) and (0, 0, 9) -> (9, -9); 64 to 32: 2080 vs 18,464
assert o11.shape == (1, 2, 5, 5) and npar(c11) == 8 == cparams(2, 3, 1)
assert o11[0, :, 0, 4].tolist() == [18.0, 9.0] and o11[0, :, 4, 0].tolist() == [9.0, -9.0]
assert (cparams(32, 64, 1), cparams(32, 64, 3)) == (2080, 18464)
assert cparams(12, 8, 5) == 2412 == npar(nn.Conv2d(8, 12, 5)) and nn.Conv2d(8, 12, 5).weight.numel() == 2400   # exercise
""")

# ---- 9.5 ----------------------------------------------------------------------------
n.md(r"""
## 9.5 Pooling and the receptive field

Pooling summarises each $2 \times 2$ window (stride 2) with its maximum or its mean, and has **zero** parameters. On the toy map after ReLU, the window $\begin{pmatrix} 18 & 18 \\ 27 & 27 \end{pmatrix}$ gives max $27$ and mean $22.5$. Move the stripe one pixel to the right and the max-pooled map is **unchanged**, $[[0, 27], [0, 27]]$, while the average-pooled one changes ($22.5 \to 11.25$). The last row and column of a $5 \times 5$ map are dropped: $\lfloor (5 - 2)/2 \rfloor + 1 = 2$.

Global average pooling averages a whole channel to one number: the toy map sums to $234$, so $234/25 = 9.36$. It makes the head independent of the picture size.

The **receptive field** $r$ of a stack grows by $(k - 1) \cdot j$ per layer, where the jump $j$ is the product of the strides so far:

$$r_\ell = r_{\ell-1} + (k_\ell - 1)\, j_{\ell-1}, \qquad j_\ell = j_{\ell-1}\, s_\ell$$

Hook CNN: conv3 gives $r = 1 + 2 = 3$; pool $2$ gives $3 + 1 \cdot 1 = 4$, $j = 2$; conv3 gives $4 + 2 \cdot 2 = 8$; pool gives $8 + 1 \cdot 2 = 10$, $j = 4$; conv3 gives $10 + 2 \cdot 4 = 18$. We measure it: the gradient of one output with respect to the input is nonzero exactly on the receptive field.
""")
n.code("""
def conv_pad(rows):
    return F.conv2d(torch.tensor(rows, dtype=torch.float32).reshape(1, 1, 5, 5), w4, padding=1)

RM = F.relu(conv_pad([[0, 0, 0, 9, 9]] * 5))
RMR = F.relu(conv_pad([[0, 0, 0, 0, 9]] * 5))            # the stripe moved one pixel right
RML = F.relu(conv_pad([[0, 0, 9, 9, 0]] * 5))            # one pixel left (the honest counter-case)
MP, MPR, MPL = (F.max_pool2d(t, 2, 2)[0, 0] for t in (RM, RMR, RML))
AP, APR = (F.avg_pool2d(t, 2, 2)[0, 0] for t in (RM, RMR))
print("max-pooled:", MP.tolist(), "| shifted right:", MPR.tolist(), "| shifted left:", MPL.tolist())
print("avg-pooled:", AP.tolist(), "| shifted right:", APR.tolist())
""")
n.code("""
# lesson 9.5 shows max pooling gives [[0, 27], [0, 27]] for both stripes (a shift that stays inside the
# window), [[27, 27], [27, 27]] one pixel left, and average pooling 22.5 -> 11.25 and 27 -> 13.5
assert MP.tolist() == [[0, 27], [0, 27]] == MPR.tolist() and MPL.tolist() == [[27, 27], [27, 27]]
assert AP.tolist() == [[0, 22.5], [0, 27]] and APR.tolist() == [[0, 11.25], [0, 13.5]]
assert F.max_pool2d(RM, 2, 2, ceil_mode=True).shape == (1, 1, 3, 3) and (5 + 2 * 0 - 2) // 2 + 1 == 2
assert RM[0, 0, 4].tolist() == [0, 0, 18, 18, 0] and RM[0, 0, :, 4].sum() == 0       # the dropped row and column
assert near(float(F.adaptive_avg_pool2d(RM, 1)), 9.36, 1e-5)
assert float(RM.sum()) == 234.0 and 234 / 25 == 9.36
assert npar(nn.Sequential(nn.MaxPool2d(2), nn.AvgPool2d(2), nn.AdaptiveAvgPool2d(1))) == 0
""")
n.code("""
big = torch.rand(1, 3, 96, 96)
print("hook CNN on 96 x 96:", tuple(cnn(big).shape), "| conv3 side", tuple(cnn[:5](big).shape[1:]))
flat_net = nn.Sequential(*list(cnn)[:5], nn.Flatten(), nn.Linear(64 * 16 * 16, 10))
assert flat_net(torch.zeros(1, 3, 64, 64)).shape == (1, 10)
try:
    flat_net(big); flat_fails = False
except RuntimeError:
    flat_fails = True
# lesson 9.5 shows global average pooling accepts 96 x 96 (conv3 is 64 x 24 x 24), a flatten head
# (16384 inputs, 163,850 weights) does not: it expects 64 * 16 * 16
assert tuple(cnn[:5](big).shape[1:]) == (64, 24, 24) and cnn(big).shape == (1, 10) and flat_fails
assert npar(nn.Linear(16384, 10)) == 163850 and 64 * 24 * 24 == 36864
""")
n.code("""
def rf_formula(layers):
    r, j, out = 1, 1, []
    for name, k, s in layers:
        r += (k - 1) * j; j *= s
        out.append((name, r, j))
    return out

def measure(mods, ch_in=3, size=64, trials=100):
    seq = nn.Sequential(*mods)
    for p in seq.parameters(): nn.init.constant_(p, 1.0 if p.dim() > 1 else 0.0)
    with torch.no_grad():
        o = seq(torch.zeros(1, ch_in, size, size))
    ci, cj = o.shape[2] // 2, o.shape[3] // 2
    union, gen = torch.zeros(size, size, dtype=torch.bool), torch.Generator().manual_seed(0)
    for _ in range(trials):
        x = torch.rand(1, ch_in, size, size, generator=gen).requires_grad_(True)
        seq(x)[0, 0, ci, cj].backward()
        union |= x.grad.abs().sum(1)[0] > 0
    rows_, cols_ = union.any(1).nonzero().flatten(), union.any(0).nonzero().flatten()
    h_, w_ = int(rows_.max() - rows_.min() + 1), int(cols_.max() - cols_.min() + 1)
    assert int(union.sum()) == h_ * w_ and h_ == w_      # a filled square
    return h_
""")
n.code("""
HK = [("conv1", 3, 1), ("pool1", 2, 2), ("conv2", 3, 1), ("pool2", 2, 2), ("conv3", 3, 1)]
mods = lambda: [nn.Conv2d(3, 16, 3, padding=1), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
                nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1)]
rf = rf_formula(HK)
meas = [measure(mods()[:i + 1]) for i in range(5)]
print("formula :", [r[1] for r in rf], "| jumps", [r[2] for r in rf])
print("measured:", meas)
# lesson 9.5 shows the receptive field of the hook CNN 3, 4, 8, 10, 18, jumps 1, 2, 2, 4, 4
assert [r[1] for r in rf] == [3, 4, 8, 10, 18] == meas and [r[2] for r in rf] == [1, 2, 2, 4, 4]
""")
n.code("""
c3 = lambda: [nn.Conv2d(3, 4, 3, padding=1)] + [nn.Conv2d(4, 4, 3, padding=1) for _ in range(2)]
st = [measure(c3()[:i + 1]) for i in range(3)]
cpm = [nn.Conv2d(3, 4, 3, padding=1), nn.MaxPool2d(2), nn.Conv2d(4, 4, 3, padding=1)]
cp = [measure(cpm[:i + 1]) for i in range(3)]
gap_r = rf[-1][1] + (16 - 1) * rf[-1][2]
print("three 3x3 convs:", st, "| conv, pool, conv:", cp, "| after global pooling:", gap_r)
# lesson 9.5 shows 3, 5, 7 for stacked 3x3 convs, 3, 4, 8 for conv-pool-conv and 78 (all 64 pixels) after GAP
assert st == [3, 5, 7] and cp == [3, 4, 8] and gap_r == 78 >= 64
# exercise: conv5, pool, conv3, conv3 -> 5, 6, 10, 14
ex = rf_formula([("a", 5, 1), ("p", 2, 2), ("b", 3, 1), ("c", 3, 1)])
assert [r[1] for r in ex] == [5, 6, 10, 14]
""")
n.code("""
one = nn.Sequential(*mods())
for p in one.parameters():
    nn.init.constant_(p, 1.0 if p.dim() > 1 else 0.0)
x = torch.rand(1, 3, 64, 64, generator=torch.Generator().manual_seed(2)).requires_grad_(True)
one(x)[0, 0, 8, 8].backward()
single = int((x.grad.abs().sum(1)[0] > 0).sum())
print("pixels with a nonzero gradient for ONE input:", single, "of the 18 x 18 = 324 in the field")
# lesson 9.5 shows max pooling sends the gradient to one cell per window: 233 pixels for one input, field 324 = 7.9 % of 4096
assert single == 233 < 18 * 18 == 324 and round(324 / 4096, 3) == 0.079
""")
n.code("""
cm = lambda h, w, ci, k, co: h * w * ci * k * k * co
m2n, m3n = cm(64, 64, 16, 3, 32), cm(64, 64, 32, 3, 64)            # the same net without pooling
tot_without = m1 + m2n + m3n + 640
print("without pooling:", tot_without, "| with pooling:", cnn_mults, "| ratio", round(tot_without / cnn_mults, 2))
# lesson 9.5 shows pooling saves a factor 8.58: 96,141,952 against 11,207,296 multiplications
assert (m2n, m3n) == (18874368, 75497472) and m2n == 4 * m2 and m3n == 16 * m3
assert tot_without == 96141952 and 8.5 < tot_without / cnn_mults < 8.6 and 16 * 64 * 64 == 4 * 16 * 32 * 32 == 65536

from torchwheel.models import SmallCNN, ResNetMini, ConvNeXtMini
has = lambda m, cls: any(isinstance(q, cls) for q in m.modules())
assert has(SmallCNN(), nn.MaxPool2d) and not has(ResNetMini(), nn.MaxPool2d) and not has(ConvNeXtMini(), nn.MaxPool2d)
assert ResNetMini().body[2].c1.stride == (2, 2) and ConvNeXtMini().stem[0].stride == (2, 2)   # strided convs instead
""")

# ---- 9.6 ----------------------------------------------------------------------------
n.md(r"""
## 9.6 The residual block

A plain deep net multiplies one Jacobian per layer on the way back, so the gradient at the first layer shrinks like a product of numbers below 1: $0.5^{10} = 0.000977$. A residual block computes $y = x + F(x)$, so $\partial y / \partial x = 1 + F'(x)$, and the product over blocks becomes $(1 + F')^{L}$: with $F' = 0.05$, $1.05^{10} = 1.629$. With $F' = a$ in three blocks the gradient expands into $2^3 = 8$ paths:

$$(1 + a)^3 = \sum_{k=0}^{3} \binom{3}{k} a^k = 1 + 1.5 + 0.75 + 0.125 = 3.375 \quad (a = 0.5)$$

The shortcut path ($k=0$) always carries gradient $1$. One block on the toy: with $F(x) = -0.5 \cdot \text{conv}(\text{ReLU}(\text{conv}(x)))$ the output at $(1,2)$ is $27 + (-13.5) = 13.5$. With zero weights $F = 0$ and the block is exactly the identity. When the shape changes, the shortcut becomes a $1 \times 1$ strided convolution (projection).
""")
n.code("""
print("0.5**10 =", 0.5 ** 10, "| 1.05**10 =", round(1.05 ** 10, 6))
a = 0.5
paths = {k: math.comb(3, k) * a ** k for k in range(4)}
x = torch.tensor(2.0, requires_grad=True)
y = x
for _ in range(3):
    y = y + 0.5 * y                                      # three residual blocks with F(x) = 0.5 x
y.backward()
# lesson 9.6 shows 0.5**10 = 0.000977, 1.05**10 = 1.629, the 8 paths 1 + 1.5 + 0.75 + 0.125 = 3.375
assert abs(0.5 ** 10 - 0.0009765625) < 1e-15 and abs(1.05 ** 10 - 1.628894626777442) < 1e-12
assert paths == {0: 1.0, 1: 1.5, 2: 0.75, 3: 0.125} and sum(paths.values()) == 3.375 == float(x.grad)
""")
n.code("""
rows6 = [[0, 0, 18, 18, -18]] + [[0, 0, 27, 27, -27]] * 3 + [[0, 0, 18, 18, -18]]
X6 = torch.tensor(rows6, dtype=torch.float32)
x6 = X6.reshape(1, 1, 5, 5)
Wa = torch.tensor([[0, 0, 0], [-1, 1, 0], [0, 0, 0]], dtype=torch.float32)       # x(i,j) - x(i,j-1)
Wb = torch.tensor([[0, 0, 0], [0, -0.5, 0], [0, 0, 0]], dtype=torch.float32)     # times -0.5
r1 = F.relu(F.conv2d(x6, Wa.reshape(1, 1, 3, 3), padding=1))
Fx = F.conv2d(r1, Wb.reshape(1, 1, 3, 3), padding=1)
out6 = x6 + Fx
print("F(x) row 1:", Fx[0, 0, 1].tolist(), "| output row 1:", out6[0, 0, 1].tolist())
""")
n.code("""
# lesson 9.6 shows F(x) = -13.5 at (1,2) only, output row 1 = [0, 0, 13.5, 27, -27], 5 pixels changed
assert Fx[0, 0].tolist() == [[0, 0, -9, 0, 0]] + [[0, 0, -13.5, 0, 0]] * 3 + [[0, 0, -9, 0, 0]]
assert out6[0, 0, 1].tolist() == [0, 0, 13.5, 27, -27] and int((Fx != 0).sum()) == 5
z33 = torch.zeros(1, 1, 3, 3)
Fz = F.conv2d(F.relu(F.conv2d(x6, z33, padding=1)), z33, padding=1)
assert torch.equal(x6 + Fz, x6)                          # zero weights: the block is the identity
""")
n.code("""
def grad_first(n_layers, residual):
    torch.manual_seed(0)
    layers = [nn.Conv2d(16, 16, 3, padding=1) for _ in range(n_layers)]
    h = torch.randn(8, 16, 64, 64, generator=torch.Generator().manual_seed(1))
    if residual:
        for i in range(0, n_layers, 2):
            h = h + layers[i + 1](F.relu(layers[i](h)))
    else:
        for layer in layers:
            h = F.relu(layer(h))
    h.mean().backward()
    return float(layers[0].weight.grad.norm())

t0 = time.time()
GN = {n_: (grad_first(n_, False), grad_first(n_, True)) for n_ in (4, 8, 16, 32)}
for n_, (p_, r_) in GN.items():
    print(f"{n_:2d} layers: plain {p_:.3e}  residual {r_:.3e}  ratio {r_ / p_:.3e}")
print(f"({time.time() - t0:.0f} s)")
""")
n.code("""
# lesson 9.6 shows the gradient at the first layer: plain 3.8e-3, 6.5e-5, 1.2e-8, 8.5e-16 for 4, 8, 16, 32 layers,
# residual about 0.05 to 0.08 at every depth, and a ratio of 16 and 8.9e13
assert GN[4][0] > GN[8][0] > GN[16][0] > GN[32][0] > 0
assert 3.5e-3 < GN[4][0] < 4.2e-3 and 6e-5 < GN[8][0] < 7e-5 and 1.1e-8 < GN[16][0] < 1.4e-8
assert 8e-16 < GN[32][0] < 9e-16 and all(0.04 < GN[k][1] < 0.09 for k in GN)
assert 15 < GN[4][1] / GN[4][0] < 17 and 8e13 < GN[32][1] / GN[32][0] < 9.5e13
""")
n.code("""
from torchwheel.models import BasicBlock
blk = BasicBlock(16, 32, stride=2)                       # a projection block: 16 to 32 channels, 64 to 32 pixels
c1, c2, sh, bn = 32 * 16 * 9, 32 * 32 * 9, 32 * 16, 2 * 32
print("block output", tuple(blk(torch.zeros(1, 16, 64, 64)).shape[1:]), "| parameters", npar(blk))
# lesson 9.6 shows 4608 + 9216 + 512 weights plus 3 BatchNorms of 64 = 14,528 parameters, 576 of them in the shortcut
assert blk(torch.zeros(1, 16, 64, 64)).shape == (1, 32, 32, 32) and (c1, c2, sh) == (4608, 9216, 512)
assert npar(blk) == c1 + c2 + sh + 3 * bn == 14528 and npar(blk.short) == sh + bn == 576
assert blk.short[0].kernel_size == (1, 1) and blk.short[0].stride == (2, 2) and blk.c1.bias is None
assert isinstance(BasicBlock(32, 32).short, nn.Identity) and npar(BasicBlock(32, 32)) == 18560
""")
n.code("""
mc1, mc2, msh = 32 * 32 * 16 * 9 * 32, 32 * 32 * 32 * 9 * 32, 32 * 32 * 16 * 32
print("multiplications:", mc1, mc2, msh, "| total", mc1 + mc2 + msh, "| additions", 32 * 32 * 32)
# lesson 9.6 shows 14,680,064 multiplications and only 32,768 additions (0.22 %) for the shortcut sum
assert (mc1, mc2, msh) == (4718592, 9437184, 524288) and mc1 + mc2 + msh == 14680064
assert 32 * 32 * 32 == 32768 and 0.002 < 32768 / 14680064 < 0.0025

net6 = ResNetMini()
kind = lambda b: "id" if isinstance(b.short, nn.Identity) else "proj"
kinds = [(kind(b), b.c1.in_channels, b.c2.out_channels) for b in net6.body]
print("ResNetMini blocks:", kinds)
assert kinds == [("id", 32, 32), ("id", 32, 32), ("proj", 32, 64), ("id", 64, 64),
                 ("proj", 64, 128), ("id", 128, 128)]
assert npar(BasicBlock(64, 128, 2).short) == 64 * 128 + 2 * 128 == 8448 and npar(BasicBlock(32, 32, 2).short) == 1088
assert [math.comb(6, k) for k in range(7)] == [1, 6, 15, 20, 15, 6, 1] and 2 ** 6 == 64      # exercise: 6 blocks, 64 paths
""")

# ---- 9.7 ----------------------------------------------------------------------------
n.md(r"""
## 9.7 The modern conv block (ConvNeXt)

A ConvNeXt block keeps the residual shape but changes the inside: **depthwise** $7 \times 7$ convolution (each channel gets its own kernel, `groups=C`), LayerNorm over channels, a $1 \times 1$ expansion to $4C$ (a `Linear` on channels), GELU, a $1 \times 1$ projection back to $C$, and the shortcut:

$$y = x + W_2\, \mathrm{GELU}\big(W_1\, \mathrm{LN}(\mathrm{DW}_{7 \times 7}(x))\big)$$

Depthwise on the RGB toy at window $(1,2)$: red with the vertical-edge kernel $27$, green with the horizontal-edge kernel $0$, blue with the horizontal-edge kernel $27$. A dense convolution would add them: $54$. Parameters at $C=128$: depthwise $128 \cdot 49 + 128 = 6400$ against a full $7 \times 7$ convolution $128 \cdot 128 \cdot 49 + 128 = 802{,}944$, $125$ times more. At $C=64$ the block has $3200 + 128 + 16{,}640 + 16{,}448 = 36{,}416$ parameters, $91\%$ of them in the two $1 \times 1$ layers, against $73{,}984$ for a `BasicBlock(64, 64)`.

LayerNorm at one pixel, vector $(27, 0, 27)$: mean $18$, variance $\frac{9^2 + 18^2 + 9^2}{3} = 162$, $\sigma = \sqrt{162 + 10^{-5}} = 12.728$, output $(9, -18, 9)/12.728 = (0.707, -1.414, 0.707)$. GELU is $x\,\Phi(x)$: $\mathrm{GELU}(0.5) = 0.5 \cdot 0.6915 = 0.3457$.
""")
n.code("""
from torchwheel.models import ConvNeXtBlock
C = 128
bb, cb = BasicBlock(C, C), ConvNeXtBlock(C)
print("c = 128: BasicBlock", npar(bb), "| ConvNeXtBlock", npar(cb), "| ratio", round(npar(bb) / npar(cb), 2))
# lesson 9.7 shows 295,424 against 138,368 parameters at 128 channels, a factor 2.14
assert bb.c1.weight.numel() == C * C * 9 == 147456 and npar(bb) == 2 * 147456 + 4 * C == 295424
assert npar(cb) == 138368 and 2.1 < npar(bb) / npar(cb) < 2.2
""")
n.code("""
def rf_width(branch, c):
    x = torch.zeros(1, c, 21, 21, requires_grad=True)
    branch(x)[0, 0, 10, 10].backward()
    nz = x.grad[0].abs().sum(0) > 0
    rows_ = nz.any(1).nonzero().flatten()
    return int(rows_.max() - rows_.min() + 1)

with torch.no_grad():
    for q in (bb.c1, bb.c2, cb.dw):
        q.weight.fill_(1.0)
w_bb, w_cb = rf_width(nn.Sequential(bb.c1, bb.c2), C), rf_width(cb.dw, C)
print("receptive field of the branch: BasicBlock", w_bb, "| ConvNeXt", w_cb)
# lesson 9.7 shows the BasicBlock branch sees 5 x 5 (two 3x3 convs) and the ConvNeXt branch 7 x 7
assert (w_bb, w_cb) == (5, 7)
""")
n.code("""
kers = [Kv, Kh, Kh]                                      # red: vertical edge, green and blue: horizontal edge
wdw = torch.stack(kers).unsqueeze(1)                     # (3, 1, 3, 3)
dw = nn.Conv2d(3, 3, 3, groups=3)
with torch.no_grad():
    dw.weight.copy_(wdw); dw.bias.zero_()
odw = dw(xi)
sums7 = [float((img[c, 1:4, 2:5] * kers[c]).sum()) for c in range(3)]
dense_out = F.conv2d(xi, wdw.reshape(1, 3, 3, 3))
print("depthwise at (1,2):", odw[0, :, 1, 2].tolist(), "| dense conv:", float(dense_out[0, 0, 1, 2]))
""")
n.code("""
# lesson 9.7 shows depthwise gives 27, 0, 27 and the dense convolution adds them to 54; 30 against 84 numbers
assert sums7 == [27.0, 0.0, 27.0] and odw[0, :, 1, 2].tolist() == sums7 and float(dense_out[0, 0, 1, 2]) == 54.0
Wfull = torch.zeros(3, 3, 3, 3)
for c in range(3):
    Wfull[c, c] = kers[c]                                # depthwise = dense with zeros outside the own channel
assert torch.equal(F.conv2d(xi, Wfull), odw) and npar(dw) == 30 and npar(nn.Conv2d(3, 3, 3)) == 84
dw128, full128 = nn.Conv2d(128, 128, 7, padding=3, groups=128), nn.Conv2d(128, 128, 7, padding=3)
assert npar(dw128) == 6400 == npar(cb.dw) and npar(full128) == 802944 and 125.4 < npar(full128) / npar(dw128) < 125.5
""")
n.code("""
lin, conv1 = nn.Linear(6, 10), nn.Conv2d(6, 10, 1)
with torch.no_grad():
    conv1.weight.copy_(lin.weight.reshape(10, 6, 1, 1)); conv1.bias.copy_(lin.bias)
xr = torch.randn(2, 6, 4, 4)
o_lin = lin(xr.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
print("Linear on channels-last vs 1x1 conv: max difference", float((o_lin - conv1(xr)).abs().max().detach()))
# lesson 9.7 shows a Linear on the channels of each pixel is a 1x1 convolution (difference below 1e-6, 70 parameters)
assert torch.allclose(o_lin, conv1(xr), atol=1e-6) and npar(lin) == npar(conv1) == 70
W11b = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, -1.0]])
assert (W11b @ torch.tensor(sums7)).tolist() == [54.0, 0.0]
""")
n.code("""
blk64 = ConvNeXtBlock(64)
parts = {k: npar(getattr(blk64, k)) for k in ("dw", "norm", "pw1", "pw2")}
print(parts, "| total", npar(blk64), "| BasicBlock(64, 64)", npar(BasicBlock(64, 64)))
# lesson 9.7 shows 3200 + 128 + 16,640 + 16,448 = 36,416, of which 33,088 (90.9 %) in the 1x1 layers, vs 73,984
assert parts == {"dw": 3200, "norm": 128, "pw1": 16640, "pw2": 16448} and npar(blk64) == 36416
assert blk64.pw1.weight.shape == (256, 64) and 0.908 < 33088 / 36416 < 0.909
assert npar(BasicBlock(64, 64)) == 2 * 36864 + 4 * 64 == 73984 and 2.03 < 73984 / 36416 < 2.04
""")
n.code("""
v = torch.tensor(sums7)
mean_, var_ = float(v.mean()), float(v.var(unbiased=False))
std_ = math.sqrt(var_ + nn.LayerNorm(3).eps)
hand = [(float(t) - mean_) / std_ for t in v]
yl = nn.LayerNorm(3)(v).detach()
print("mean", mean_, "var", var_, "std", round(std_, 3), "| LayerNorm", [round(float(t), 3) for t in yl])
# lesson 9.7 shows mean 18, variance 162, std 12.728 and the output (0.707, -1.414, 0.707)
assert (mean_, var_) == (18.0, 162.0) and abs(std_ - 12.7279) < 1e-3
assert torch.allclose(yl, torch.tensor(hand), atol=1e-5) and [round(float(t), 3) for t in yl] == [0.707, -1.414, 0.707]
assert torch.allclose(nn.LayerNorm(3)(v * 10), yl, atol=1e-4) and npar(nn.LayerNorm(64)) == 128
""")
n.code("""
xs = [-2.0, -0.5, 0.0, 0.5, 2.0]
Phi = lambda t: 0.5 * (1 + math.erf(t / math.sqrt(2)))
gel = [round(t * Phi(t), 4) for t in xs]
print("GELU:", gel, "| ReLU:", [max(t, 0.0) for t in xs])
# lesson 9.7 shows GELU(-2, -0.5, 0, 0.5, 2) = -0.0455, -0.1543, 0, 0.3457, 1.9545 and its minimum -0.17 at -0.75
assert gel == [-0.0455, -0.1543, 0.0, 0.3457, 1.9545] and [round(Phi(t), 4) for t in xs] == [0.0228, 0.3085, 0.5, 0.6915, 0.9772]
assert all(abs(t * Phi(t) - float(F.gelu(torch.tensor(t)))) < 1e-6 for t in xs)
grid = torch.linspace(-3, 3, 6001); gv = F.gelu(grid)
t0_ = torch.tensor(0.0, requires_grad=True); F.gelu(t0_).backward()
assert -0.76 < float(grid[gv.argmin()]) < -0.74 and -0.171 < float(gv.min()) < -0.169 and near(float(t0_.grad), 0.5)
""")
n.code("""
x = torch.randn(8, 64, 16, 16)
t = blk64.dw(x).permute(0, 2, 3, 1)
t = blk64.pw2(F.gelu(blk64.pw1(blk64.norm(t)))).permute(0, 3, 1, 2)
print("depthwise 7x7 keeps 16 x 16:", (16 + 2 * 3 - 7) // 1 + 1, "| block output", tuple((x + t).shape))
# lesson 9.7 shows the traced block on 8 tiles of 64 x 16 x 16: ... 8 x 16 x 16 x 256 after the expansion ...
assert torch.equal(x + t, blk64(x)) and blk64.pw1(blk64.norm(blk64.dw(x).permute(0, 2, 3, 1))).shape == (8, 16, 16, 256)
""")
n.code("""
cnx, res, small = ConvNeXtMini(), ResNetMini(), SmallCNN()
blocks = [npar(b) for b in cnx.body if isinstance(b, ConvNeXtBlock)]
print("parameters: SmallCNN", npar(small), "| ResNetMini", npar(res), "| ConvNeXtMini", npar(cnx), "| blocks", blocks)
# lesson 9.7 shows 288,746 / 696,618 / 412,970 parameters; ConvNeXt blocks 10,016 x 2, 36,416 x 2, 138,368 x 2
assert (npar(small), npar(res), npar(cnx)) == (288746, 696618, 412970)
assert blocks == [10016, 10016, 36416, 36416, 138368, 138368]
assert all(m(torch.zeros(2, 3, 64, 64)).shape == (2, 10) for m in (cnx, res, small))
""")
n.code("""
pos2 = 16 * 16
m_dw, m_pw = pos2 * 64 * 49, 2 * pos2 * 64 * 256
m_basic = 2 * pos2 * 64 * 64 * 9
print("stage 2 block: depthwise", m_dw, "| pointwise", m_pw, "| BasicBlock", m_basic)
# lesson 9.7 shows 802,816 + 8,388,608 = 9,191,424 multiplications (91.3 % in the 1x1 layers) against 18,874,368
assert m_dw == 802816 and m_pw == 8388608 and m_dw + m_pw == 9191424 and 0.912 < m_pw / (m_dw + m_pw) < 0.913
assert m_basic == 18874368 and 2.05 < m_basic / (m_dw + m_pw) < 2.06 and pos2 * 64 * 64 * 49 == 64 * m_dw
assert npar(ConvNeXtBlock(32)) == 1600 + 64 + 4224 + 4128 == 10016 and 3.63 < 36416 / 10016 < 3.64     # exercise
""")

# ---- 9.8 ----------------------------------------------------------------------------
n.md(r"""
## 9.8 Live: three CNNs side by side on a small EuroSAT subset

The three networks of the chapter from `torchwheel.models`, all taking $3 \times 64 \times 64$ and giving 10 logits:

- `SmallCNN`: conv-BN-ReLU twice, max pool, three stages (288,746 parameters).
- `ResNetMini`: stem, then six `BasicBlock`s with shortcuts, downsampling by stride 2 (696,618 parameters).
- `ConvNeXtMini`: $2 \times 2$ stride-2 stem, six `ConvNeXtBlock`s (depthwise $7 \times 7$, LayerNorm, $4\times$ MLP), LayerNorm downsampling (412,970 parameters).

Same data, same seed, same optimiser (AdamW, learning rate 2e-3, batch 64), same random flip + rotation by $k \cdot 90$ degrees. We print parameters, seconds per epoch and validation accuracy.

This is **one seed on 480 training tiles for 4 epochs, not a result**: the validation set has 60 tiles, so one tile is 1.7 points, and the networks have barely started to learn. The honest comparison, 13 epochs on the full dataset with 5 seeds, is Experiment 9.9 below.
""")
n.code("""
from torchwheel.data import stratified_split, channel_stats, TensorBatches, flip_rot90

torch.set_num_threads(min(8, os.cpu_count() or 1))        # the live part may use more threads
Xs, Ys = load_eurosat(DATA_DIR, cache=CACHE, per_class=60)
sp = stratified_split(Ys)
tr, va = torch.tensor(sp["train"]), torch.tensor(sp["val"])
mean8, std8 = channel_stats(Xs[tr])                       # train tiles only
train = TensorBatches(Xs[tr], Ys[tr], mean8, std8, 64, shuffle=True, seed=0, augment=flip_rot90)
val = TensorBatches(Xs[va], Ys[va], mean8, std8, 200)
print("tiles", tuple(Xs.shape), "| train", len(tr), "| val", len(va))
assert Xs.shape == (600, 3, 64, 64) and len(tr) + len(va) <= 600 and len(va) >= 50
""")
n.code("""
EPOCHS, LR8 = 4, 2e-3

@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    hit = sum(int((model(x).argmax(1) == y).sum()) for x, y in loader)
    return hit / sum(len(y) for _, y in loader)

def fit(cls, seed=0):
    torch.manual_seed(seed)
    model = cls()
    opt = torch.optim.AdamW(model.parameters(), lr=LR8)
    t0 = time.time()
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in train:
            opt.zero_grad(); F.cross_entropy(model(xb), yb).backward(); opt.step()
    return dict(params=npar(model), sec=(time.time() - t0) / EPOCHS, val=accuracy(model, val))
""")
n.code("""
T98, RES = time.time(), {}
for cls in (SmallCNN, ResNetMini, ConvNeXtMini):
    RES[cls.__name__] = fit(cls)
    r = RES[cls.__name__]
    print(f"{cls.__name__:13s} params {r['params']:7,d}  {r['sec']:5.1f} s/epoch  "
          f"val {100 * r['val']:5.1f} %")
print(f"three runs, {EPOCHS} epochs each: {time.time() - T98:.0f} s  (one seed, not a result)")
""")
n.code("""
assert [r["params"] for r in RES.values()] == [288746, 696618, 412970]
assert all(0.0 < r["val"] <= 1.0 and r["sec"] > 0 for r in RES.values())
assert RES["ResNetMini"]["sec"] > RES["SmallCNN"]["sec"]       # the 32-channel blocks at full 64 x 64 cost the most
print("parameters match lesson 9.7; ResNetMini is the slowest per epoch (full-resolution stage)")
print(f"total notebook time: {time.time() - T_NB:.0f} s")
""")
n.md(r"""
## Where to go next: Experiment 9.9

The three numbers above are one seed on a few hundred tiles. The real question, which of the architectures is better on EuroSAT and by more than the seed noise, is answered in `repo/experiments/e9_9.ipynb` (Experiment 9.9). It uses the full EuroSAT split, 13 epochs, and 5 seeds on a T4 GPU, and adds `ViTMini` from torchwheel as a reference, with paired differences between neighbours.

Its result, test accuracy, mean $\pm$ 95 % half-width over 5 seeds:

| Model | Parameters | Test accuracy | Seconds per epoch (T4) |
|---|---|---|---|
| SmallCNN | 288,746 | 96.46 $\pm$ 0.33 % | 4.9 |
| ResNetMini | 696,618 | 96.27 $\pm$ 0.77 % | 13.0 |
| ConvNeXtMini | 412,970 | 92.09 $\pm$ 0.21 % | 5.8 |
| ViTMini | 895,370 | 89.21 $\pm$ 0.17 % | 1.1 |

| Paired difference | Mean, points [95 % interval] | Verdict |
|---|---|---|
| ResNetMini - SmallCNN | -0.19 [-0.86, +0.49] | not distinguishable from 0 |
| ConvNeXtMini - ResNetMini | -4.19 [-5.02, -3.35] | real, negative |
| ViTMini - ConvNeXtMini | -2.87 [-3.19, -2.56] | real, negative |

Read it honestly: the shortcut of `ResNetMini` did not buy accuracy over the plain `SmallCNN` at this depth (six blocks are not deep enough to need it, section 9.6), and **`ConvNeXtMini` lost to `ResNetMini` by 4.2 points at this budget**. The modern block is lighter than `BasicBlock` (section 9.7) and its recipe was tuned for long training on large datasets; with 13 epochs on 21,600 tiles it has not caught up. This is a statement about this budget, not about ConvNeXt in general. Run the experiment on Colab with a T4 to reproduce it.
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

def _top(line, sep):
    """split line at top-level occurrences of sep (outside brackets and quotes)"""
    parts, depth, q, cur, i = [], 0, None, "", 0
    while i < len(line):
        ch = line[i]
        if q:
            if ch == q: q = None
        elif ch in "\"'": q = ch
        elif ch in "([{": depth += 1
        elif ch in ")]}": depth -= 1
        if not q and depth == 0 and line.startswith(sep, i):
            parts.append(cur); cur = ""; i += len(sep); continue
        cur += ch; i += 1
    parts.append(cur)
    return parts


def _wrap_long(src):
    out = []
    for l in src.split("\n"):
        if len(l) <= 100 or l.lstrip().startswith("#"):
            out.append(l); continue
        ind = " " * (len(l) - len(l.lstrip()))
        body = l.strip()
        if body.startswith("assert ") and len(_top(body[7:], " and ")) > 1:
            out += [ind + "assert " + p for p in _top(body[7:], " and ")]
            continue
        k = body.find("(")
        if k > 0 and body.endswith(")") and body[:k].replace(".", "").replace("_", "").isalnum():
            args = _top(body[k + 1:-1], ", ")
            lines, cur = [], ""
            for a in args:
                piece = a + ", "
                if len(ind) + 4 + len(cur) + len(piece) > 98 and cur:
                    lines.append(cur.rstrip()); cur = ""
                cur += piece
            lines.append(cur.rstrip().rstrip(","))
            out += [ind + body[:k + 1]] + [ind + "    " + x for x in lines] + [ind + ")"]
            continue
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
        for part in _split(_wrap_long(_fix_comments(c["source"]))):
            new.append({**c, "source": part})
    else:
        new.append(c)
n.cells = new

out = Path(__file__).resolve().parent.parent / "ch09" / "ch09.ipynb"
n.save(out)
print("wrote", out, len(n.cells), "cells")
