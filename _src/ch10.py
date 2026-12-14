"""Source of repo/ch10/ch10.ipynb - Chapter 10: Attention and Transformers (tokens, embedding, self-attention by hand, SDPA, names model with attention, ViT, LLM bridge). Build: py -3.12 repo/_src/ch10.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md(r"""
# Chapter 10: Attention and Transformers, from 27 characters to a Vision Transformer

Every theory lesson of this chapter has one small example whose numbers you can check on paper. This notebook recomputes them, one section per lesson, and `assert`s that they match what the lesson showed. Each section opens with a short theory cell (the idea, the formula, the hand calculation), then the code.

- 10.1 Tokens: characters to ids, the 27-symbol vocabulary, `emma`, and the loss of a model that knows nothing (ln 27).
- 10.2 `nn.Embedding` by hand: a lookup is a one-hot vector times a matrix, and its gradient touches only the rows that were used.
- 10.3 Self-attention by hand: Q, K, V, scores, the causal mask, softmax weights, outputs.
- 10.4 `F.scaled_dot_product_attention` with `is_causal=True` gives the same numbers as 10.3.
- 10.5 Live: port the names model to PyTorch, train it on your CPU, add one causal self-attention layer, compare the validation loss and the sampled names.
- 10.7 The Vision Transformer: a 64x64 tile cut into 16 patches of 768 numbers, and the parameter count of `ViTMini`.
- 10.9 The bridge to the LLM course: the same block, counted for a 54,619-parameter toy and for GPT-2 small.

Sections 10.1 to 10.4, 10.7 and 10.9 take seconds. Section 10.5 trains two small networks for 5,000 steps each and takes about a minute or two on one CPU thread. Lessons 10.6 and 10.8 are experiments, in `../experiments/`. The names file is downloaded if it is missing.
""")
n.code("""
import sys, os, math, time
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
npar = lambda m: sum(p.numel() for p in m.parameters())
close = lambda a, b, atol=0.0051: torch.allclose(torch.as_tensor(a, dtype=torch.float32),
                                                 torch.as_tensor(b, dtype=torch.float32), atol=atol)
print("torch", torch.__version__)
""")

# ---- 10.1 ----------------------------------------------------------------------------
n.md(r"""
## 10.1 Tokens: the same wheel, with characters

A network only reads numbers, so text has to become ids first. A **token** is one piece of text and its **id** is its row number in a vocabulary. Characters are the smallest honest choice: the vocabulary is the dot (start and end of a name, id 0) and `a` to `z` (ids 1 to 26), so $V = 27$.

A name is written `.name.`. Every position gives one training pair, *the ids so far* $\to$ *the next id*. For `emma` the ids are $[5, 13, 13, 1]$ and the pairs are $.\to e$, $.e\to m$, $.em\to m$, $.emm\to a$, $.emma\to .$.

A model that knows nothing gives every id the probability $1/V$, and cross-entropy is $-\ln p$:

$$\mathcal{L}_0 = -\ln \frac{1}{27} = \ln 27 = 3.2958 \qquad (\ln 10 = 2.3026 \text{ for ten classes}).$$

One-hot vectors are wasteful: 12 ids take 12 numbers, but 12 one-hot rows of width 27 take $12 \times 27 = 324$, which is 13.5 times more.
""")
n.code("""
CHARS = "." + "abcdefghijklmnopqrstuvwxyz"                  # id 0 is the dot, ids 1..26 are a..z
STOI = {c: i for i, c in enumerate(CHARS)}
V = len(CHARS)
encode = lambda s: [STOI[c] for c in s]
print("vocabulary size", V, "|", CHARS)
print("emma ->", encode("emma"), "| .emma. ->", encode(".emma."))
assert V == 27 and CHARS == ".abcdefghijklmnopqrstuvwxyz"
assert encode("emma") == [5, 13, 13, 1]              # lesson 10.1 shows emma = 5, 13, 13, 1
assert encode(".emma.") == [0, 5, 13, 13, 1, 0]
""")
n.code("""
ids = encode(".emma.")
pairs = [(ids[:i], ids[i]) for i in range(1, len(ids))]
for ctx, tgt in pairs:
    print("".join(CHARS[i] for i in ctx).ljust(6), "->", CHARS[tgt], f"   ids {ctx} -> {tgt}")
assert [t for _, t in pairs] == [5, 13, 13, 1, 0]    # lesson 10.1 shows targets e, m, m, a, .
""")
n.code("""
stream = encode(".emma.ava.mia.")                    # three names in one stream, cut into a batch of 3 x 4
starts, T4 = [0, 5, 9], 4
x = torch.tensor([stream[s:s + T4] for s in starts])
y = torch.tensor([stream[s + 1:s + T4 + 1] for s in starts])
print("x =", x.tolist(), "\\ny =", y.tolist())
assert x.tolist() == [[0, 5, 13, 13], [0, 1, 22, 1], [0, 13, 9, 1]]       # lesson 10.1 shows this batch
assert y.tolist() == [[5, 13, 13, 1], [1, 22, 1, 0], [13, 9, 1, 0]] and x.numel() == 12
""")
n.code("""
p0 = 1 / V
loss0 = -math.log(p0)
print(f"uniform guess: p = {p0:.3f}, loss = ln 27 = {loss0:.4f}   (ln 10 = {math.log(10):.4f})")
print("ids:", x.numel(), "numbers | one-hot:", x.numel() * V, "numbers | ratio", x.numel() * V / x.numel())
assert round(p0, 3) == 0.037 and round(loss0, 4) == 3.2958 and round(math.log(10), 4) == 2.3026   # lesson 10.1
assert x.numel() * V == 324 and x.numel() * V / x.numel() == 27 and 324 / 24 == 13.5               # 324 one-hot vs 12 ids (bytes 1296 vs 96 = 13.5)
""")

# ---- 10.2 ----------------------------------------------------------------------------
n.md(r"""
## 10.2 `nn.Embedding` by hand

An embedding is a table $W$ with one row per token. Looking up token $i$ is the same as multiplying the one-hot vector $e_i$ by $W$:

$$ \text{emb}(i) = W[i] = e_i^\top W .$$

The lesson's toy table has 5 tokens (`. a e m n`) and width 3. For `m` (id 3) the one-hot is $[0,0,0,1,0]$ and the product has 15 multiplications, 12 of them by zero:

$$ [0,0,0,1,0]\,W = 1\cdot[-2,1,4] = [-2, 1, 4]. $$

The gradient flows back the same way: row $i$ of $\partial\mathcal{L}/\partial W$ is the sum of the upstream gradients of every position that used token $i$. Rows never used get zero. With learning rate 0.5, one SGD step moves only those rows.
""")
n.code("""
Wt = torch.tensor([[1, 0, 2], [3, -1, 0], [0, 2, 1], [-2, 1, 4], [1, 3, -1]], dtype=torch.float32)   # . a e m n
emb = nn.Embedding(5, 3)
with torch.no_grad():
    emb.weight.copy_(Wt)
onehot = F.one_hot(torch.tensor(3), 5).float()          # the token m
by_hand = onehot @ Wt
print("one-hot", onehot.tolist(), "@ W =", by_hand.tolist(), "| nn.Embedding:", emb(torch.tensor(3)).tolist())
assert by_hand.tolist() == [-2, 1, 4]                   # lesson 10.2 shows the row [-2, 1, 4]
assert torch.equal(by_hand, emb(torch.tensor(3)).detach())
assert (onehot[:, None] * Wt).eq(0).sum().item() == 12 and Wt.numel() == 15   # 15 products, 12 of them zero
""")
n.code("""
ids = torch.tensor([[2, 3, 3, 1], [1, 4, 4, 2]])          # emma and anne in the toy vocabulary
out = emb(ids)
print("input", tuple(ids.shape), "-> output", tuple(out.shape))
print("emma:", out[0].tolist())
assert out.shape == (2, 4, 3) and out.numel() == 24      # lesson 10.2 shows (2, 4) -> (2, 4, 3)
assert out[0].tolist() == [[0, 2, 1], [-2, 1, 4], [-2, 1, 4], [3, -1, 0]]
assert out[1, 1].tolist() == [1, 3, -1]
""")
n.code("""
G = torch.tensor([[1, 0, -1], [2, 1, 0], [0, 1, 1], [-1, 2, 0]], dtype=torch.float32)   # upstream gradient of 'emma'
e1 = nn.Embedding(5, 3)
with torch.no_grad():
    e1.weight.copy_(Wt)
e1(torch.tensor([2, 3, 3, 1])).backward(G)
print("grad of W:\\n", e1.weight.grad)
assert e1.weight.grad.tolist() == [[0, 0, 0], [-1, 2, 0], [1, 0, -1], [2, 2, 1], [0, 0, 0]]  # lesson 10.2
""")
n.code("""
with torch.no_grad():
    W1 = e1.weight - 0.5 * e1.weight.grad                # one SGD step, lr 0.5
print("after one step:\\n", W1)
touched = (e1.weight.grad != 0).any(1).nonzero().flatten().tolist()
assert W1.tolist() == [[1, 0, 2], [3.5, -2, 0], [-0.5, 2, 1.5], [-3, 0, 3.5], [1, 3, -1]]   # lesson 10.2
assert touched == [1, 2, 3] and len(touched) == 3        # rows 0 and 4 were never used: they do not move
size = 50000 * 768
print("GPT-sized table 50,000 x 768 =", f"{size:,}", "parameters,", size * 4 / 1e6, "MB in fp32")
assert size == 38_400_000 and size * 4 / 1e6 == 153.6
""")

# ---- 10.3 ----------------------------------------------------------------------------
n.md(r"""
## 10.3 Self-attention by hand: Q, K, V and the causal mask

Every token makes three vectors from its input row $x$: a query $q = xW_Q$ (what am I looking for), a key $k = xW_K$ (what do I offer) and a value $v = xW_V$ (what I hand over). Score of token $i$ for token $j$, scaled, masked and normalised:

$$ S = QK^\top, \qquad A = \operatorname{softmax}\Big(\frac{S}{\sqrt{d_k}} + M\Big), \qquad O = AV, $$

where $M_{ij} = -\infty$ for $j > i$ (a token must not see the future) and $0$ otherwise. Dividing by $\sqrt{d_k}$ keeps the scores at variance about 1 when $d_k$ grows.

The lesson's toy has 3 tokens, $d = d_k = 2$:

$$ S_{2,:} = [1, 3, 4], \quad \frac{S_{2,:}}{\sqrt 2} = [0.71, 2.12, 2.83], \quad e^{(\cdot)} = [2.03, 8.34, 16.92], \quad \text{sum } 27.29, $$

$$ A_{2,:} = [0.07, 0.31, 0.62], \qquad O_{2,:} = 0.07\,[1,0] + 0.31\,[0,2] + 0.62\,[1,2] = [0.69, 1.85]. $$

Row 0 can only see itself, so $A_{0,:} = [1, 0, 0]$ and $O_0 = V_0$.
""")
n.code("""
X = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
Wq = torch.tensor([[1., 1.], [0., 1.]])
Wk = torch.tensor([[1., 0.], [1., 1.]])
Wv = torch.tensor([[1., 0.], [0., 2.]])
Q, K, Vv = X @ Wq, X @ Wk, X @ Wv
print("Q", Q.tolist(), "\\nK", K.tolist(), "\\nV", Vv.tolist())
assert Q.tolist() == [[1, 1], [0, 1], [1, 2]]            # lesson 10.3 shows Q, K, V
assert K.tolist() == [[1, 0], [1, 1], [2, 1]]
assert Vv.tolist() == [[1, 0], [0, 2], [1, 2]]
""")
n.code("""
S = Q @ K.T
dk = Q.shape[-1]
Ss = S / math.sqrt(dk)
print("S =", S.tolist(), "\\nS / sqrt(2) =", Ss.round(decimals=2).tolist())
assert S.tolist() == [[1, 2, 3], [0, 1, 1], [1, 3, 4]]     # lesson 10.3 shows S
assert close(Ss, [[0.71, 1.41, 2.12], [0.0, 0.71, 0.71], [0.71, 2.12, 2.83]])
assert round(math.sqrt(dk), 2) == 1.41
""")
n.code("""
mask = torch.tril(torch.ones(3, 3, dtype=torch.bool))     # True = allowed: token i sees tokens j <= i
Sm = Ss.masked_fill(~mask, float("-inf"))
A = torch.softmax(Sm, dim=-1)
print("mask\\n", mask.int().tolist(), "\\nA =\\n", A.round(decimals=2))
assert close(A, [[1, 0, 0], [0.33, 0.67, 0], [0.07, 0.31, 0.62]])       # lesson 10.3 shows A
assert close(torch.softmax(Ss, -1)[1], [0.2, 0.4, 0.4]) and close(torch.softmax(Ss, -1)[0], [0.14, 0.28, 0.58])
""")
n.code("""
e = torch.exp(Ss[2])
print("row 2: exp =", e.round(decimals=2).tolist(), "sum", round(e.sum().item(), 2), "-> A =", (e / e.sum()).round(decimals=2).tolist())
O = A @ Vv
print("O =", O.round(decimals=2).tolist())
assert close(e, [2.03, 8.34, 16.92], 0.0051) and abs(e.sum().item() - 27.29) < 0.006
assert close(O, [[1.0, 0.0], [0.33, 1.34], [0.69, 1.85]])    # lesson 10.3 shows O
assert close(A[2:] @ Vv, [[0.69, 1.85]]) and close(torch.softmax(Ss, -1)[0] @ Vv, [0.72, 1.72])  # without the mask row 0 would see the future
""")
n.code("""
for d in (1, 4, 16, 64, 256):                            # why divide by sqrt(d_k): the variance of q.k
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(20000, d, generator=g), torch.randn(20000, d, generator=g)
    s = (q * k).sum(1)
    vs = (s / math.sqrt(d)).var().item()
    print(f"d_k {d:3d}: var(q.k) = {s.var().item():7.2f}   var(q.k / sqrt(d_k)) = {vs:.2f}")
    assert abs(s.var().item() - d) < 0.1 * d and abs(vs - 1) < 0.1   # lesson 10.3: var = d_k, scaled = 1
""")
n.code("""
for T_ in (8, 256, 4096):                                 # the score matrix is T x T
    print(f"T {T_:5d}: {T_ * T_:>12,} entries = {T_ * T_ * 4:>12,} bytes (fp32)")
assert (8 * 8, 256 * 256, 4096 * 4096) == (64, 65536, 16777216)      # lesson 10.3 shows 64, 65,536, 16,777,216
assert 4096 * 4096 * 4 == 67_108_864 and (256 * 256) // (8 * 8) == 1024
assert 8 * 8 * 4096 * 4096 * 4 == 4_294_967_296           # batch 8, 8 heads, T = 4096
""")

# ---- 10.4 ----------------------------------------------------------------------------
n.md(r"""
## 10.4 `F.scaled_dot_product_attention`

PyTorch has the whole formula of 10.3 as one call, $O = \operatorname{softmax}(QK^\top/\sqrt{d_k} + M)\,V$, with the scale $1/\sqrt{d_k}$ built in and the causal mask switched on by `is_causal=True`. It runs a fused kernel that never writes the $T \times T$ matrix to memory: for $T = 4096$, 12 heads, batch 8 that matrix would be 6.44 GB in fp32, the output is 100.7 MB.

Check on the toy: the call must return the $O$ of 10.3, and on random tensors it must agree with the long way to about $10^{-7}$.
""")
n.code("""
q, k, v = Q[None], K[None], Vv[None]                     # add the batch dimension: (1, 3, 2)
O_sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print("sdpa:", O_sdpa.shape, O_sdpa[0].round(decimals=2).tolist())
print("max |sdpa - by hand| =", (O_sdpa[0] - O).abs().max().item())
assert O_sdpa.shape == (1, 3, 2)                          # lesson 10.4 shows (1, 3, 2)
assert close(O_sdpa[0], [[1.0, 0.0], [0.33, 1.34], [0.69, 1.85]])
assert (O_sdpa[0] - O).abs().max().item() < 1e-6          # lesson 10.4 shows about 1.2e-7
""")
n.code("""
g = torch.Generator().manual_seed(0)
qr, kr, vr = (torch.randn(2, 3, 16, 8, generator=g) for _ in range(3))     # batch 2, 3 heads, T 16, head size 8
causal = torch.triu(torch.full((16, 16), float("-inf")), 1)
long_way = torch.softmax(qr @ kr.transpose(-1, -2) / math.sqrt(8) + causal, -1) @ vr
fused = F.scaled_dot_product_attention(qr, kr, vr, is_causal=True)
print("random (2, 3, 16, 8): max difference", (fused - long_way).abs().max().item())
assert (fused - long_way).abs().max().item() < 1e-5      # lesson 10.4 shows about 3.6e-7
""")
n.code("""
bool_mask = torch.tril(torch.ones(3, 3, dtype=torch.bool))     # True = may look
O_bool = F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask)
O_free = F.scaled_dot_product_attention(q, k, v)         # no mask: row 0 sees the future
print("bool mask equals is_causal:", torch.allclose(O_bool, O_sdpa))
print("no mask, row 0:", O_free[0, 0].round(decimals=2).tolist())
assert torch.allclose(O_bool, O_sdpa, atol=1e-6)
assert close(O_free[0, 0], [0.72, 1.72])                  # lesson 10.4 shows [0.72, 1.72] without the mask
T_, heads, dm = 1024, 12, 768
print("GPT-2 small: batch 8 x", heads, "heads =", 8 * heads, "score matrices of", T_, "x", T_)
assert 8 * 12 == 96 and dm // heads == 64
assert 96 * 1024 * 1024 * 4 == 402_653_184               # lesson 10.4 shows 402.7 MB at T = 1024
assert 96 * 4096 * 4096 * 4 == 6_442_450_944             # and 6.44 GB at T = 4096
assert 8 * 4096 * 768 * 4 == 100_663_296                 # the fused output: 100.7 MB
""")

# ---- 10.5 ----------------------------------------------------------------------------
n.md(r"""
## 10.5 Live: the names model in PyTorch, then one attention layer

The model predicts the next character of a name from the previous $T = 8$ characters (left-padded with the dot). The data is `names.txt`: 32,033 lowercase baby names, split 90 % / 10 % **by name** (seed 0), so no validation name is ever seen in training. A name of length $L$ gives $L + 1$ samples. We measure the mean cross-entropy on the validation samples in **nats per character**; a model that knows nothing scores $\ln 27 = 3.2958$ (10.1).

Two models with the same embedding width $d = 32$:

- **baseline (no attention).** $\text{emb} \to \text{flatten}\ (8 \times 32 = 256) \to \text{Linear}(256, H) \to \text{GELU} \to \text{Linear}(H, 27)$. Every character is embedded alone; nothing looks at another character before the MLP mixes the flat vector.
- **one attention layer.** $h = \text{emb}(x) + \text{pos}$, then one pre-norm causal self-attention block with 4 heads, $h \leftarrow h + W_O\,\operatorname{SDPA}(q, k, v)$ (10.4), then the same flatten and MLP with $H = 128$.

The baseline gets a wider hidden layer, $H = 144$, so both models have the same number of parameters (41,787): the attention block is not paid for with extra capacity.

**One seed, not a result.** This section trains each model once. Section 10.6, the experiment, repeats it over 5 seeds.
""")
n.code("""
import urllib.request

NB_DIR = Path("/content/repo/ch10") if ON_COLAB else Path.cwd()
NAMES_DIR = Path("/content/data/names") if ON_COLAB else NB_DIR / ".." / ".." / "data" / "names"
NAMES_FILE = NAMES_DIR / "names.txt"
URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"      # the SSA site blocks scripts
if not NAMES_FILE.exists():
    NAMES_DIR.mkdir(parents=True, exist_ok=True)
    print("downloading names.txt from", URL)
    urllib.request.urlretrieve(URL, NAMES_FILE)
NAMES = NAMES_FILE.read_text().split()
print(len(NAMES), "names, first five:", NAMES[:5], "| longest", max(map(len, NAMES)), "characters")
assert len(NAMES) == 32033 and set("".join(NAMES)) <= set(CHARS[1:])
""")
n.code("""
T, D, HEADS = 8, 32, 4                                       # context window, embedding width, attention heads

def windows(names):
    xs, ys = [], []
    for nm in names:
        ids = [0] + encode(nm) + [0]                          # '.name.'
        for i in range(1, len(ids)):
            ctx = ids[max(0, i - T):i]
            xs.append([0] * (T - len(ctx)) + ctx)             # left-pad with the dot
            ys.append(ids[i])
    return torch.tensor(xs), torch.tensor(ys)

perm = torch.randperm(len(NAMES), generator=torch.Generator().manual_seed(0)).tolist()
cut = int(0.9 * len(NAMES))
train_names, val_names = [NAMES[i] for i in perm[:cut]], [NAMES[i] for i in perm[cut:]]
Xtr, Ytr = windows(train_names)
Xva, Yva = windows(val_names)
print("train", len(train_names), "names ->", tuple(Xtr.shape), "| val", len(val_names), "names ->", tuple(Xva.shape))
print("emma, second sample:", windows(["emma"])[0][1].tolist(), "-> predicts", windows(["emma"])[1][1].item(), "(m = 13)")
assert windows(["emma"])[0][1].tolist() == [0] * 6 + [0, 5] and windows(["emma"])[1][1].item() == 13
""")
n.code("""
class Baseline(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.fc1, self.fc2 = nn.Linear(T * D, hidden), nn.Linear(hidden, V)
    def forward(self, x):
        h = self.emb(x).flatten(1)                            # (B, T * D)
        return self.fc2(F.gelu(self.fc1(h)))                  # (B, 27) logits
""")
n.code("""
class WithAttention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, D), nn.Embedding(T, D)
        self.ln = nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.fc1, self.fc2 = nn.Linear(T * D, hidden), nn.Linear(hidden, V)
    def forward(self, x):
        B = x.shape[0]
        h = self.emb(x) + self.pos(torch.arange(T))           # (B, T, D)
        q, k, v = self.qkv(self.ln(h)).view(B, T, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)    # token t sees tokens <= t
        h = h + self.proj(a.transpose(1, 2).reshape(B, T, D))          # residual
        return self.fc2(F.gelu(self.fc1(h.flatten(1))))
""")
n.code("""
P_ATT = npar(WithAttention(128))
H_BASE = min(range(8, 1024), key=lambda h: abs(npar(Baseline(h)) - P_ATT))   # match the parameter count
P_BASE = npar(Baseline(H_BASE))
print(f"baseline      : hidden {H_BASE} -> {P_BASE:,} parameters")
print(f"with attention: hidden 128 -> {P_ATT:,} parameters")
assert H_BASE == 144 and P_BASE == P_ATT == 41787          # the same counts as Experiment 10.6
""")
n.code("""
STEPS, BATCH, LR, WD, WARM = 5000, 256, 3e-3, 0.01, 100

@torch.no_grad()
def val_loss(model):
    model.eval()
    tot = sum(F.cross_entropy(model(Xva[i:i + 8192]), Yva[i:i + 8192], reduction="sum").item()
              for i in range(0, len(Xva), 8192))
    return tot / len(Xva)                                     # nats per character

def train(make, seed=0):
    torch.manual_seed(seed)                                   # seed first, then the model
    model = make().train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    g = torch.Generator().manual_seed(seed)                   # the batches depend on the seed only
    for step in range(STEPS):
        cos = math.cos(math.pi * (step - WARM) / (STEPS - WARM))
        lr = LR * (step + 1) / WARM if step < WARM else LR * 0.5 * (1 + cos)
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = torch.randint(0, len(Xtr), (BATCH,), generator=g)
        loss = F.cross_entropy(model(Xtr[idx]), Ytr[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return model
""")
n.code("""
t = time.time()
base = train(lambda: Baseline(H_BASE))
v_base = val_loss(base)
print(f"baseline      : val loss {v_base:.4f} nats/char   ({time.time() - t:.0f} s)")
t = time.time()
att = train(lambda: WithAttention(128))
v_att = val_loss(att)
print(f"with attention: val loss {v_att:.4f} nats/char   ({time.time() - t:.0f} s)")
assert 1.5 < v_base < math.log(27) and 1.5 < v_att < math.log(27)     # far below a guess, far above zero
""")
n.code("""
print(f"baseline - attention = {v_base - v_att:+.4f} nats/char (> 0: attention better)")
print("verdict of this ONE seed:", "attention is better" if v_att < v_base else "attention is NOT better")
print("uniform guess ln 27 =", round(math.log(27), 4), "| the lesson-10.1 loss we started from")
""")
n.code("""
@torch.no_grad()
def sample(model, k=10, seed=1234, max_len=20):
    model.eval(); g = torch.Generator().manual_seed(seed); out = []
    for _ in range(k):
        ctx, name = [0] * T, ""
        for _ in range(max_len):
            p = F.softmax(model(torch.tensor([ctx])), dim=-1)
            i = torch.multinomial(p, 1, generator=g).item()
            if i == 0:
                break
            name += CHARS[i]; ctx = ctx[1:] + [i]
        out.append(name)
    return out
""")
n.code("""
s_base, s_att = sample(base), sample(att)
print("baseline      :", s_base)
print("with attention:", s_att)
assert len(s_base) == len(s_att) == 10 and all(set(s) <= set(CHARS[1:]) for s in s_base + s_att)
""")
n.md(r"""
**Read this honestly.** The two numbers above come from **one seed**: it is one draw, not a result. The ten sampled names are a quick look at quality, not a measurement. An attention layer pays off when the answer depends on *which* earlier characters matter; here the window is only 8 characters and the MLP already sees all of them, so the room for a gain is small and the seed-to-seed noise can be as large as the difference. If your single seed shows attention ahead, one seed can point the other way on the next run; if it shows attention behind, the same caution applies. The result is the 5-seed experiment at the end of this notebook.
""")

# ---- 10.7 ----------------------------------------------------------------------------
n.md(r"""
## 10.7 The Vision Transformer: an image as 16 tokens

A 64x64 EuroSAT tile is cut into a $4 \times 4$ grid of $16 \times 16$ patches. Each patch is flattened into one token of $3 \times 16 \times 16 = 768$ numbers and projected to width $d$ by one linear map, and that map is exactly a `Conv2d(3, d, kernel_size=16, stride=16)`:

$$ n = \Big(\frac{64}{16}\Big)^2 = 16 \text{ tokens}, \qquad 16 \times 768 = 12{,}288 = 3 \times 64 \times 64, \qquad \text{params} = 768\,d + d = 49{,}216 \ (d = 64). $$

The lesson's toy: a $4 \times 4$ image, $2 \times 2$ patches, a $4 \times 2$ matrix $W$. Patch 0 is $[1, 0, 0, 1]$, so token 0 is $1\cdot[1,0] + 0 + 0 + 1\cdot[0,2] = [1, 2]$. With a `[CLS]` token in front there are 17 tokens, and full attention has $17^2 = 289$ scores (153 with a causal mask).
""")
n.code("""
patch, tile = 16, 64
grid = tile // patch
print("grid", grid, "x", grid, "=", grid * grid, "tokens of", 3 * patch * patch, "numbers | total", grid * grid * 3 * patch * patch)
assert grid == 4 and grid * grid == 16 and 3 * patch * patch == 768       # lesson 10.7 shows 16 patches of 768
assert grid * grid * 768 == 12288 == 3 * tile * tile
img = torch.randn(8, 3, 64, 64)
tokens = F.unfold(img, kernel_size=16, stride=16).transpose(1, 2)           # (8, 16, 768): the patches, flattened
print("F.unfold:", tuple(img.shape), "->", tuple(tokens.shape))
assert tokens.shape == (8, 16, 768)
""")
n.code("""
X4 = torch.tensor([[1, 0, 2, 1], [0, 1, 1, 0], [3, 1, 0, 2], [1, 2, 1, 1]], dtype=torch.float32)
patches = F.unfold(X4[None, None], kernel_size=2, stride=2)[0].T           # (4 patches, 4 numbers)
Wp = torch.tensor([[1, 0], [0, 1], [1, -1], [0, 2]], dtype=torch.float32)
tok = patches @ Wp
print("patches", patches.tolist(), "\\ntokens", tok.tolist())
assert patches.tolist() == [[1, 0, 0, 1], [2, 1, 1, 0], [3, 1, 1, 2], [0, 2, 1, 1]]   # lesson 10.7
assert tok.tolist() == [[1, 2], [3, 0], [4, 4], [1, 3]]
assert Wp.numel() == 8
""")
n.code("""
conv = nn.Conv2d(3, 64, kernel_size=16, stride=16)
out_conv = conv(img)
out_tok = out_conv.flatten(2).transpose(1, 2)
via_linear = tokens @ conv.weight.flatten(1).T + conv.bias
print("Conv2d:", tuple(out_conv.shape), "-> tokens", tuple(out_tok.shape), "| params", npar(conv))
print("conv == unfold @ W + b:", torch.allclose(out_tok, via_linear, atol=1e-5))
assert out_conv.shape == (8, 64, 4, 4) and out_tok.shape == (8, 16, 64)   # lesson 10.7 shows (8, 64, 4, 4) -> (8, 16, 64)
assert torch.allclose(out_tok, via_linear, atol=1e-5)
assert conv.weight.numel() == 49152 and conv.bias.numel() == 64 and npar(conv) == 49216
""")
n.code("""
seq = torch.tensor([[0, 0], [1, 2], [3, 0], [4, 4], [1, 3]], dtype=torch.float32)   # [CLS] + 4 toy tokens
w = torch.softmax(torch.tensor([0., 1., 0., 2., 1.]), dim=0)
print("scores 0 1 0 2 1 -> weights", w.round(decimals=2).tolist(), "| 17 tokens: open", 17 * 17, "causal", 17 * 18 // 2)
assert close(w, [0.07, 0.18, 0.07, 0.5, 0.18]) and abs(torch.exp(torch.tensor([0., 1., 0., 2., 1.])).sum().item() - 14.83) < 0.01
assert (17 * 17, 17 * 18 // 2, 16 * 16, 16 * 17 // 2) == (289, 153, 256, 136)
assert (5 * 5, 5 * 6 // 2) == (25, 15)
""")
n.code("""
from torchwheel.models import ViTMini

vit = ViTMini(patch=16, d=64, depth=2, n_heads=4)
parts = {nm: npar(m) for nm, m in [("patch", vit.patch), ("norm", vit.norm), ("head", vit.head)]}
parts.update(cls=vit.cls.numel(), pos=vit.pos.numel(), blocks=npar(vit.blocks))
print(parts, "| one block", npar(vit.blocks[0]), "| total", npar(vit))
assert parts == dict(patch=49216, norm=128, head=650, cls=64, pos=1088, blocks=99968)   # lesson 10.7 shows these parts
assert npar(vit.blocks[0]) == 49984 and npar(vit) == 151114
""")
n.code("""
blk = vit.blocks[0]
print("attention", npar(blk.attn), "| mlp", npar(blk.mlp), "| two norms", npar(blk.n1) + npar(blk.n2))
assert npar(blk.attn) == 16640 and npar(blk.mlp) == 33088 and npar(blk.n1) + npar(blk.n2) == 256
assert round(100 * 99968 / 151114, 1) == 66.2 and round(100 * 49216 / 151114, 1) == 32.6    # blocks 66.2 %, patch embedding 32.6 %
logits = vit(torch.randn(8, 3, 64, 64))
assert logits.shape == (8, 10)
""")

# ---- 10.9 ----------------------------------------------------------------------------
n.md(r"""
## 10.9 Where the LLM course starts

A GPT is the block of 10.5 repeated $L$ times between a token embedding and an output head. Parameters per block with width $d$, 4 heads of size $d/4$ and an MLP ratio of 4:

$$ \underbrace{3d^2 + d^2}_{\text{attention: } 4d^2} + \underbrace{8d^2}_{\text{MLP}} = 12\,d^2 \ \text{(weights)}, \qquad d = 64:\ 12 \cdot 64^2 = 49{,}152 \ (+ \text{biases and norms} = 49{,}984). $$

Scores per head: $T^2$; a vocabulary of $V$ tokens starts at loss $\ln V$. Characters make long sequences ($T^2$ grows), whole words make a huge table; **subwords** (BPE) sit between: `the cat sat on the mat` is 22 characters or 6 subwords, so the score matrix shrinks from $22^2 = 484$ to $6^2 = 36$, a factor 13.4.
""")
n.code("""
from torchwheel.models import CharModel

tiny = CharModel(27, ctx=16, d=64, n_blocks=1, n_heads=4)
print("toy GPT (27 chars, T 16, d 64, 1 block):", f"{npar(tiny):,}", "parameters")
assert npar(tiny) == 54619                                  # lesson 10.9 shows 54,619
assert npar(tiny.embed) == 1728 and npar(tiny.pos_embed) == 1024 and npar(tiny.blocks) == 49984 and npar(tiny.head) == 1755
assert 12 * 64 * 64 == 49152 and 16 * 16 == 256 and round(math.log(27), 4) == 3.2958
""")
n.code("""
def gpt2_params(V_, T_, d, L, tied=True):
    block = 2 * 2 * d + (d * 3 * d + 3 * d) + (d * d + d) + (d * 4 * d + 4 * d) + (4 * d * d + d)
    return V_ * d + T_ * d + L * block + 2 * d + (0 if tied else V_ * d), block

total, block = gpt2_params(50257, 1024, 768, 12)
print("GPT-2 small:", f"{total:,}", "parameters | one block", f"{block:,}", "| token table", f"{50257 * 768:,}")
assert (total, block) == (124_439_808, 7_087_872)           # lesson 10.9 shows 124,439,808 and 7,087,872 per block
assert gpt2_params(50257, 1024, 768, 12, tied=False)[0] == 163_037_184 and 50257 * 768 == 38_597_376
assert round(total / npar(tiny), 1) == 2278.3 and total * 4 == 497_759_232
""")
n.code("""
sent = "the cat sat on the mat"
sub = ["the", " cat", " sat", " on", " the", " mat"]
print(len(sent), "characters vs", len(sub), "subwords | scores", len(sent) ** 2, "vs", len(sub) ** 2, "| ratio", round(len(sent) ** 2 / len(sub) ** 2, 1))
print("loss of a model that knows nothing: ln 27 =", round(math.log(27), 4), "| ln 50257 =", round(math.log(50257), 4))
assert "".join(sub) == sent and (len(sent), len(sub)) == (22, 6)
assert (len(sent) ** 2, len(sub) ** 2) == (484, 36) and round(484 / 36, 1) == 13.4     # lesson 10.9 shows 484 vs 36
assert round(math.log(50257), 4) == 10.8249 and 1024 ** 2 == 1_048_576
""")

# ---- close ----------------------------------------------------------------------------
n.md(r"""
## Experiment 10.6: does attention help? The measured answer

Open `../experiments/e10_6.ipynb` (it ran on a Colab T4 in under 2 minutes). It repeats exactly the comparison of section 10.5 with the recipe above, parameters matched (41,787 each), over **5 seeds**, and reports a paired 95 % interval. Its result (`e_runs/e10_6_results.json`):

| model | parameters | val loss (nats/char), mean of 5 seeds | 95 % interval |
|---|---|---|---|
| no attention (hidden 144) | 41,787 | 2.0108 | [2.0065, 2.0151] |
| one attention block (hidden 128) | 41,787 | 2.0213 | [2.0181, 2.0245] |

Paired difference (no attention minus one attention): **-0.0105 nats/char, 95 % CI [-0.0125, -0.0084]**. The interval is below 0, so the difference is real, and it points the other way from what you might expect: **on this task, with this window and this recipe, one attention block was slightly WORSE than the MLP**, by about half a percent. The reason is the one named in 10.5: with 8 characters in the window and an MLP that already reads all of them, attention has little to add, and its parameters would have bought a wider MLP.

This is why a single seed (section 10.5) is not a result. The experiment is. If your own run of 10.5 came out the other way round, that is one seed pointing the other way, and the 5-seed table is what you can rely on.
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

out = Path(__file__).resolve().parent.parent / "ch10" / "ch10.ipynb"
n.save(out)
print("wrote", out, len(n.cells), "cells")
