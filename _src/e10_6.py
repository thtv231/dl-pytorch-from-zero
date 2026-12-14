"""Source of repo/experiments/e10_6.ipynb - Experiment 10.6: does one attention block help a character-level name model? Val loss measured.
Build: py -3.12 repo/_src/e10_6.py   (also writes e_runs/e10_6_in.ipynb = helper cell + these cells)"""
import json
from pathlib import Path

from nb import NB
from e_common import SETUP

n = NB()
n.md("""
# Experiment 10.6: does attention help? Val loss measured

**Question.** On a character-level model of baby names, does adding ONE causal self-attention block to an embedding + MLP model lower the validation loss, once the parameter counts are matched and the answer is averaged over 5 seeds? A difference counts only if the 95 % interval of the paired difference excludes 0.

**Data.** The vocabulary is the one of lesson 10.1: 27 tokens, `.` = id 0 and `a`..`z` = ids 1..26 (every name is written `.name.`, the dot marks start and end). The names are `names.txt`: about 32,000 (32,033) lowercase US baby names (the list that starts emma, olivia, ava), derived from the US Social Security Administration baby-name data that the course names (10.1) come from. The SSA site refuses scripted downloads (HTTP "Access Denied"), so the cell below downloads this list from the public `karpathy/makemore` repository; no other dataset is used. Names are split 90 % / 10 % **by name** (seed 0): the val names never appear in training.

**Samples.** The context is a fixed window of `T = 8` previous characters (left-padded with `.`); the target is the next character. A name of length L gives L + 1 samples.

**Models, same data, same everything else.**
- (a) *no attention*: `nn.Embedding(27, 32)` -> flatten the 8 x 32 window -> `Linear(256, H)` -> GELU -> `Linear(H, 27)`.
- (b) *one attention block*: embedding + learned position vectors, then ONE block `x = x + proj(sdpa(q, k, v, is_causal=True))` on `LayerNorm(x)` (4 heads, `F.scaled_dot_product_attention`), then the same flatten -> `Linear(256, 128)` -> GELU -> `Linear(128, 27)`.
- The hidden width H of (a) is chosen so the parameter counts are as close as possible (both are printed). The attention block and the position vectors cost parameters; (a) spends them on a wider hidden layer.

**Recipe.** AdamW, learning rate 3e-3, weight decay 0.01, batch 256, 5,000 steps, 100 warm-up steps then cosine to 0, same seeds for both models (seed first, then the model). Metric: mean cross-entropy on all val samples, in nats per character (a uniform guess gives ln 27 = 3.2958). Off a CUDA GPU the first cell switches to a tiny SMOKE version (2 seeds, 60 steps) that only checks the code. Budget on a T4: about 4 minutes.
""")
n.code(SETUP)
n.code("""
import urllib.request
import torch.nn as nn
import torch.nn.functional as F

NB_DIR = Path("/content/repo/experiments") if ON_COLAB else Path.cwd()
NAMES_DIR = Path("/content/data/names") if ON_COLAB else NB_DIR / ".." / ".." / "data" / "names"
NAMES_FILE = NAMES_DIR / "names.txt"
NAMES_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"   # the SSA site itself blocks scripts
if not NAMES_FILE.exists():
    NAMES_DIR.mkdir(parents=True, exist_ok=True)
    print("downloading names.txt from", NAMES_URL)
    urllib.request.urlretrieve(NAMES_URL, NAMES_FILE)
NAMES = NAMES_FILE.read_text().split()
print(len(NAMES), "names, first five:", NAMES[:5], "| longest", max(map(len, NAMES)), "characters")

CHARS = "." + "abcdefghijklmnopqrstuvwxyz"                     # the vocabulary of lesson 10.1: 27 tokens, '.' = 0, a = 1 ... z = 26
STOI = {c: i for i, c in enumerate(CHARS)}
V, T, D, HEADS = 27, 8, 32, 4                                  # vocabulary, context window, embedding width, attention heads
assert set("".join(NAMES)) <= set(CHARS[1:]) and V == len(CHARS)

def windows(names):
    # every name as '.name.', every position as one sample: the previous T ids (left-padded with '.') -> the next id
    xs, ys = [], []
    for nm in names:
        ids = [0] + [STOI[c] for c in nm] + [0]
        for i in range(1, len(ids)):
            ctx = ids[max(0, i - T):i]
            xs.append([0] * (T - len(ctx)) + ctx); ys.append(ids[i])
    return torch.tensor(xs), torch.tensor(ys)

perm = torch.randperm(len(NAMES), generator=torch.Generator().manual_seed(0)).tolist()
cut = int(0.9 * len(NAMES))
train_names, val_names = [NAMES[i] for i in perm[:cut]], [NAMES[i] for i in perm[cut:]]
if SMOKE:
    train_names, val_names = train_names[:2000], val_names[:300]
Xtr, Ytr = (t.to(DEVICE) for t in windows(train_names))
Xva, Yva = (t.to(DEVICE) for t in windows(val_names))
print("train names", len(train_names), "-> samples", tuple(Xtr.shape), "| val names", len(val_names), "-> samples", tuple(Xva.shape))
print("example: second sample of '.emma.' ->", windows(["emma"])[0][1].tolist(), "predicts", windows(['emma'])[1][1].item(), "(m = 13)")
""")
n.code("""
class NoAttn(nn.Module):
    # (a) embedding of the T previous characters, flattened, then an MLP: no token ever looks at another token before the MLP
    def __init__(self, hidden):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.fc1, self.fc2 = nn.Linear(T * D, hidden), nn.Linear(hidden, V)
    def forward(self, x):
        h = self.emb(x).flatten(1)                                   # (B, T*D)
        return self.fc2(F.gelu(self.fc1(h)))

class OneAttn(nn.Module):
    # (b) the same, with ONE causal self-attention block between the embedding and the MLP
    def __init__(self, hidden):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, D), nn.Embedding(T, D)
        self.ln = nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.fc1, self.fc2 = nn.Linear(T * D, hidden), nn.Linear(hidden, V)
    def forward(self, x):
        B = x.shape[0]
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))   # (B, T, D)
        q, k, v = self.qkv(self.ln(h)).view(B, T, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)   # three (B, heads, T, D/heads)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)    # causal: token t only looks at tokens <= t
        h = h + self.proj(a.transpose(1, 2).reshape(B, T, D))           # residual
        return self.fc2(F.gelu(self.fc1(h.flatten(1))))

H_B = 128
P_B = count_params(OneAttn(H_B))
H_A = min(range(8, 1024), key=lambda h: abs(count_params(NoAttn(h)) - P_B))   # width of (a) that matches the parameters of (b)
P_A = count_params(NoAttn(H_A))
print(f"(a) no attention : hidden {H_A:3d} -> {P_A:,} parameters")
print(f"(b) one attention: hidden {H_B:3d} -> {P_B:,} parameters  (attention block + positions + layer norm = {P_B - count_params(NoAttn(H_B)):,})")
print(f"difference {P_A - P_B:+,} parameters ({100 * (P_A - P_B) / P_B:+.2f} %)")
MODELS = {"no_attention": lambda: NoAttn(H_A), "one_attention": lambda: OneAttn(H_B)}
""")
n.code("""
STEPS, BATCH, LR, WD, WARM = (60, 64, 3e-3, 0.01, 10) if SMOKE else (5000, 256, 3e-3, 0.01, 100)
SEEDS = [0, 1] if SMOKE else [0, 1, 2, 3, 4]
T0 = time.time()

@torch.no_grad()
def val_loss(model):
    model.eval()
    tot = sum(F.cross_entropy(model(Xva[i:i + 8192]), Yva[i:i + 8192], reduction="sum").item() for i in range(0, len(Xva), 8192))
    model.train()
    return tot / len(Xva)                                            # nats per character

def train(make, seed):
    seed_everything(seed)                                            # seed first, then the model
    model = make().to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    g = torch.Generator(device=DEVICE).manual_seed(seed)             # the batches depend on the seed only, not on the model
    for step in range(STEPS):
        lr = LR * (step + 1) / WARM if step < WARM else LR * 0.5 * (1 + math.cos(math.pi * (step - WARM) / (STEPS - WARM)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = torch.randint(0, len(Xtr), (BATCH,), device=DEVICE, generator=g)
        loss = F.cross_entropy(model(Xtr[idx]), Ytr[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return model, loss.item()

@torch.no_grad()
def sample(model, k=5, seed=1234, max_len=20):
    # k names from the model: start from '...', draw the next id from softmax, stop at '.'
    model.eval(); g = torch.Generator(device=DEVICE).manual_seed(seed); out = []
    for _ in range(k):
        ctx, name = [0] * T, ""
        for _ in range(max_len):
            p = F.softmax(model(torch.tensor([ctx], device=DEVICE)), dim=-1)
            i = torch.multinomial(p, 1, generator=g).item()
            if i == 0:
                break
            name += CHARS[i]; ctx = ctx[1:] + [i]
        out.append(name)
    return out

RUNS, SAMPLES = [], {}
print(f"{STEPS} steps, batch {BATCH}, lr {LR}, weight decay {WD}, seeds {SEEDS}; uniform guess ln 27 = {math.log(27):.4f}")
for key, make in MODELS.items():
    for seed in SEEDS:
        t = time.time()
        model, last = train(make, seed)
        v = val_loss(model)
        RUNS.append(dict(model=key, seed=seed, val_loss=v, last_train_batch_loss=last, seconds=time.time() - t))
        if seed == SEEDS[0]:
            SAMPLES[key] = sample(model)                             # samples from the seed-0 model, sampling seed fixed
        print(f"{key:14s} seed {seed}: val loss {v:.4f} nats/char   {time.time() - t:.1f} s", flush=True)
""")
n.code("""
by = {k: [r["val_loss"] for r in RUNS if r["model"] == k] for k in MODELS}
SUMMARY = {}
print(f"{'model':16s} {'params':>8} {'val loss (nats/char)':>24} {'95% CI':>20}")
for k, p in (("no_attention", P_A), ("one_attention", P_B)):
    c = mean_ci(by[k]); SUMMARY[k] = dict(params=p, **c)
    print(f"{k:16s} {p:>8,} {c['mean']:>14.4f} +/- {c['half']:.4f}   [{c['lo']:.4f}, {c['hi']:.4f}]")
d = paired_diff_ci(by["one_attention"], by["no_attention"])          # mean(no_attention - one_attention), paired by seed: positive = attention is better
verdict = ("REAL: attention lowers the val loss (CI above 0)" if d["lo"] > 0 else
           "REAL, the other way: attention raises the val loss (CI below 0)" if d["hi"] < 0 else "not distinguishable from 0")
print(f"\\npaired difference (no attention - one attention) = {d['mean']:+.4f} nats/char, 95% CI [{d['lo']:+.4f}, {d['hi']:+.4f}] (n = {d['n']}) -> {verdict}")
print("\\nfive sampled names per model (seed-0 model, sampling seed 1234):")
for k in MODELS:
    print(f"  {k:14s}", SAMPLES[k])
OUT = dict(question="does one causal attention block lower val loss on character-level names", dataset="names.txt (32,033 names, makemore list of SSA baby names)",
           vocab=V, context=T, d_model=D, heads=HEADS, steps=STEPS, batch=BATCH, lr=LR, weight_decay=WD, seeds=SEEDS, smoke=SMOKE,
           params=dict(no_attention=P_A, one_attention=P_B), hidden=dict(no_attention=H_A, one_attention=H_B),
           summary=SUMMARY, paired_diff_no_minus_one=dict(d, verdict=verdict), samples=SAMPLES, runs=RUNS,
           total_minutes=(time.time() - T0) / 60, device=str(DEVICE), torch=torch.__version__)
RESULTS_DIR = NB_DIR / "results"; RESULTS_DIR.mkdir(exist_ok=True)
path = RESULTS_DIR / ("e10_6_smoke.json" if SMOKE else "e10_6.json")
path.write_text(json.dumps(OUT, indent=1))
print("\\nsaved", path, "| total", f"{OUT['total_minutes']:.1f} min")
print(json.dumps(OUT, indent=1))
""")
n.md("""
## What this means

Read the verdict line first. The difference is real only if its interval excludes 0; it holds for this window length (8), this recipe and this size of model, with parameters matched (the no-attention model gets a wider hidden layer). The five sampled names are a quick look at quality, not a measurement: the val loss is the number. An attention block pays off when the answer depends on *which* earlier characters matter; with a window of 8 characters and an MLP that already sees all of them, the room for a gain is small, and the table says how small.
""")
out = Path(__file__).resolve().parents[1] / "experiments" / "e10_6.ipynb"
n.save(out)
runs = Path(__file__).resolve().parents[2] / "e_runs"
ref = json.loads((runs / "e9_9_in.ipynb").read_text(encoding="utf-8"))
nb = json.loads(out.read_text(encoding="utf-8"))
nb["cells"].insert(0, ref["cells"][0])
nb["metadata"] = ref["metadata"]
(runs / "e10_6_in.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("ok", len(n.cells), "cells")
