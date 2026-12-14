"""Source of repo/experiments/e11_8.ipynb - Experiments 11.8 + 11.9: data-size curve (1 %, 10 %, 100 %) for probe / last stage / LoRA r8 / full on convnext_tiny, and the final ladder with rung 6.
Build: py -3.12 repo/_src/e11_8.py   (also writes e_runs/e11_8_in.ipynb = e9_9_in helper cell + these cells)"""
import json
import pprint
import re
from pathlib import Path

from nb import NB
from e_common import SETUP, DATA, SPLIT

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "e_runs"


# ---- the numbers of rungs 1-5 are READ from the result files at build time (never typed), then embedded with their source ----
def printed(nbname, pattern):
    nb = json.loads((RUNS / nbname).read_text(encoding="utf-8"))
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            for line in "".join(o.get("text", [])).splitlines():
                m = re.search(pattern, line)
                if m:
                    return float(m.group(1)) / 100, float(m.group(2)) / 100
    raise SystemExit(f"pattern {pattern!r} not found in {nbname}")


e7 = json.loads((RUNS / "e7_8_results.json").read_text())
e8 = json.loads((RUNS / "e8_7_results.json").read_text())
e9 = json.loads((RUNS / "e9_9b_results.json").read_text())
r1 = printed("e4_7_out.ipynb", r"Rung 1, logistic regression: test accuracy ([\d.]+) % \+/- ([\d.]+)")
r2 = printed("e5_7_out.ipynb", r"r2_mlp\s+test accuracy ([\d.]+) % \+/- ([\d.]+)")
best_opt = max(e7["mean_ci"], key=lambda k: e7["mean_ci"][k]["mean"])
PRIOR = [
    dict(rung="1", model="logistic regression", mean=r1[0], half=r1[1], n=5, source="Experiment 4.7, 5 seeds"),
    dict(rung="2", model="MLP, 1 hidden layer of 256", mean=r2[0], half=r2[1], n=5, source="Experiment 5.7, 5 seeds"),
    dict(rung="3", model=f"same MLP, best optimizer ({best_opt})", mean=e7["mean_ci"][best_opt]["mean"], half=e7["mean_ci"][best_opt]["half"],
         n=e7["mean_ci"][best_opt]["n"], source="Experiment 7.8, tuned, 5 seeds"),
    dict(rung="3+", model="same MLP + all Chapter 8 regularisers", mean=e8["all"]["test_mean"], half=e8["all"]["test_half"], n=None,
         source="Experiment 8.7, all regularisers"),
    dict(rung="4", model="SmallCNN", mean=e9["summary"]["cnn"]["mean"], half=e9["summary"]["cnn"]["half"], n=e9["summary"]["cnn"]["n"],
         source="Experiment 9.9, 13 epochs x 5 seeds"),
    dict(rung="5a", model="ResNetMini", mean=e9["summary"]["resnet"]["mean"], half=e9["summary"]["resnet"]["half"], n=e9["summary"]["resnet"]["n"],
         source="Experiment 9.9, 13 epochs x 5 seeds"),
    dict(rung="5b", model="ConvNeXtMini", mean=e9["summary"]["convnext"]["mean"], half=e9["summary"]["convnext"]["half"], n=e9["summary"]["convnext"]["n"],
         source="Experiment 9.9, 13 epochs x 5 seeds"),
]
PRIOR.append(dict(rung="ViT", model="ViTMini (Chapter 10, next to the CNNs, not a rung)", mean=e9["summary"]["vit"]["mean"], half=e9["summary"]["vit"]["half"], n=e9["summary"]["vit"]["n"],
                  source="Experiment 9.9, 13 epochs x 5 seeds"))
PRIOR_SRC = "PRIOR = " + pprint.pformat(PRIOR, width=150, sort_dicts=False)

n = NB()
n.md("""
# Experiments 11.8 and 11.9: how much does pretraining help as the data shrinks, and rung 6 of the ladder

**Question 11.8.** On EuroSAT, a pretrained ConvNeXt-tiny can be used four ways: **probe** (frozen backbone, train a linear head on cached features), **partial** (last stage + head), **LoRA** (rank-8 adapters on every `nn.Linear` of the backbone + head), **full** (everything). Which one wins with **1 %**, **10 %** and **100 %** of the training tiles? An interval is reported wherever there is more than one seed.

**Question 11.9.** The best method at 100 % is **rung 6**. The last cell prints the whole ladder, rungs 1 to 6, with the source file of each number.

**Backbone.** `torchvision.models.convnext_tiny` with `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` (downloaded the first time), last layer replaced by `Linear(768, 10)`. The same construction and the same trainable-parameter counts as Experiment 12 part F (lessons 11.1 to 11.4): probe 7,690; last stage (`features[7]`) + head 14,297,098; LoRA r8 + head 537,610 (the count is asserted against a formula); full 27,827,818.

**Settings from the theory lessons.**
- Backbone learning rate **10 x lower than the head** (lesson 11.3): head 1e-3; last stage 1e-4; full fine-tune backbone 1e-4; LoRA adapters 5e-4 (they start at zero and are the only new numbers in the backbone, so they may move faster). AdamW, weight decay 0.05, 5 % warm-up then cosine to 0, gradient norm clipped at 1.
- Frozen parts run in `eval()` mode: `convnext_tiny` has 0 BatchNorm and 23 LayerNorm layers, so there are no running statistics to protect, and `eval()` also switches off the stochastic depth (0.1) in the frozen blocks. Only the full fine-tune runs in `train()` mode.
- Preprocessing (lesson 11.5): ImageNet mean/std, tiles **resized from 64 x 64 to 224 x 224** (bilinear, on the GPU; no crop, because a crop would cut the border of a 64-pixel tile). The tiles stay uint8 on the GPU. Augmentation for partial/LoRA/full: the course `flip_rot90`; the probe uses features of the plain tiles (computed once, no augmentation).
- fp16 `autocast` + `GradScaler` (a T4 has no fast bf16), `channels_last`, the biggest batch that fits (measured). Test accuracy is read once per run, after training; validation tiles are not used (no early stopping, no model selection: the settings above are fixed in advance).

**Subsets.** Stratified 1 %, 10 % and 100 % of the course **train** split (21,600 tiles; same split as Chapters 4 to 9: 80/10/10, seed 0), nested (the 1 % tiles are inside the 10 % tiles), chosen with seed 0 and the same for every run. The seed of a run changes the head initialisation, the LoRA `A` matrices, the order of the batches and the augmentation. Val and test are the course split, unchanged (2,700 test tiles).

**Time.** About **35 minutes** on a Colab T4 including both downloads. The plan is fixed by design, so it does not depend on the speed of your machine: **20 / 8 / 4 epochs** at 1 % / 10 % / 100 % and **3 / 3 / 1 seeds**. The budget cell only times one step of each method to print an estimate. Order of the runs: first one seed for every cell (1 %, then 10 %, then 100 %), then the extra seeds at 1 % and 10 %. Off a CUDA GPU the notebook runs a SMOKE version (random weights, size 64, tiny subsets, 1 epoch) that only checks the code.
""")
n.code("""
import time
T_ALL0 = time.time()                                   # a clock for the printed time estimates
""")
n.code(SETUP)
n.code("""
import copy
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from torchwheel.data import flip_rot90

SIZE = 64 if SMOKE else 224                            # SMOKE keeps the 64 x 64 tiles as they are
def elapsed():
    return time.time() - T_ALL0
def tick(label):
    print(f"[elapsed {elapsed() / 60:5.1f} min] {label}", flush=True)
def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
tick(f"torchvision {torchvision.__version__}, input size {SIZE}")
""")
n.code(DATA)
n.code(SPLIT)
n.code("""
if SMOKE:                                              # tiny subsets, only to check that every cell runs
    g0 = torch.Generator().manual_seed(1)
    tr = tr[torch.randperm(len(tr), generator=g0)[:200]]; va = va[:50]; te = te[:100]
    print("SMOKE subsets: train / val / test", len(tr), len(va), len(te))
XU8 = X_u8.to(DEVICE)                                  # all tiles as uint8 on the GPU (27,000 x 3 x 64 x 64 = 332 MB)
YG = Y.to(DEVICE)
TR_IDX, TE_IDX = tr.to(DEVICE), te.to(DEVICE)
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

def prep(xu8, g=None):
    # uint8 tiles -> float -> (course augmentation) -> resize to SIZE -> ImageNet normalisation -> channels_last
    x = xu8.float().div_(255)
    if g is not None:
        x = flip_rot90(x, g)
    if SIZE != x.shape[-1]:
        x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    return ((x - IM_MEAN) / IM_STD).contiguous(memory_format=torch.channels_last)

def subset_positions(frac, seed=0):
    # stratified, nested: the first round(frac x count) tiles of each class in a fixed per-class shuffle (positions inside the train split)
    ytr, g, pos = Y[tr], torch.Generator().manual_seed(seed), []
    for c in range(len(CLASSES)):
        p = (ytr == c).nonzero().flatten()
        p = p[torch.randperm(len(p), generator=g)]
        pos.append(p[:max(1, round(frac * len(p)))])
    return torch.cat(pos).sort().values
SIZES = {"1%": 0.01, "10%": 0.10, "100%": 1.0}
POS = {k: subset_positions(f) for k, f in SIZES.items()}
for k, p in POS.items():
    print(f"{k:>5}: {len(p):6d} train tiles, per class {torch.bincount(Y[tr][p], minlength=10).tolist()}")
assert set(POS["1%"].tolist()) <= set(POS["10%"].tolist())
tick("data on the GPU")
""")
n.code("""
# the backbone: pretrained weights are read once into CPU memory, every run builds a fresh model from them
PRE_SD = None
if not SMOKE:
    PRE_SD = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1).state_dict()        # downloads about 110 MB the first time
print("pretrained weights:", "ImageNet-1k V1 loaded" if PRE_SD else "NONE (SMOKE: random weights, the numbers mean nothing)")

class LoRALinear(nn.Module):
    # y = W x + (alpha / r) * B (A x); W frozen; B starts at zero so the model starts exactly as the pretrained one (as in Experiment 12 part F)
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

def add_lora(module, skip, r=8):
    n_wrapped = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child is not skip:
            setattr(module, name, LoRALinear(child, r)); n_wrapped += 1
        else:
            n_wrapped += add_lora(child, skip, r)
    return n_wrapped

# parameter-count formulas for convnext_tiny with a 10-class head (the ones of Experiment 12 part F)
DIMS, DEPTHS, NC, RANK = (96, 192, 384, 768), (3, 3, 9, 3), 10, 8
block = lambda c: 8 * c * c + 58 * c
head = 768 * NC + NC
FORMULA = {
    "probe": head,
    "partial": DEPTHS[3] * block(768) + head,
    "full": (3 * 96 * 16 + 96 + 2 * 96) + sum(2 * DIMS[i] + 4 * DIMS[i] * DIMS[i + 1] + DIMS[i + 1] for i in range(3))
            + sum(DEPTHS[i] * block(DIMS[i]) for i in range(4)) + 2 * 768 + head,
    "lora": sum(DEPTHS[i] * RANK * (DIMS[i] + 4 * DIMS[i]) * 2 for i in range(4)) + head,
}
print("trainable parameters by formula:", FORMULA)
LR_HEAD, LR_BB, LR_LORA, WD, WARMUP, CLIP = 1e-3, 1e-4, 5e-4, 0.05, 0.05, 1.0
AMP = DEVICE.type == "cuda"
""")
n.code('''
def build(kind, seed):
    """A fresh model for one run: pretrained weights, new Linear(768, 10) head, the requested parts trainable. Seed first, then the model."""
    seed_everything(seed)
    m = convnext_tiny(weights=None)
    if PRE_SD is not None:
        m.load_state_dict(PRE_SD)
    m.classifier[2] = nn.Linear(768, NC)                           # the new head
    if kind == "lora":
        assert add_lora(m, skip=m.classifier[2]) == 36             # the two 1x1 convolutions of each of the 18 blocks, written as Linear
        for nme, p in m.named_parameters():
            p.requires_grad_(nme.endswith((".A", ".B")) or nme.startswith("classifier.2"))
        bb = [p for nme, p in m.named_parameters() if nme.endswith((".A", ".B"))]
        lr_bb = LR_LORA
    elif kind == "partial":
        for p in m.parameters():
            p.requires_grad_(False)
        bb = list(m.features[7].parameters()); lr_bb = LR_BB          # the last stage; the final LayerNorm stays frozen (lessons 11.1, 11.3)
    else:                                                            # full
        bb = [p for nme, p in m.named_parameters() if not nme.startswith("classifier.2")]; lr_bb = LR_BB
    for p in bb + list(m.classifier[2].parameters()):
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n_train == FORMULA[kind], (kind, n_train, FORMULA[kind])
    groups = [{"params": bb, "lr": lr_bb}, {"params": list(m.classifier[2].parameters()), "lr": LR_HEAD}]
    return m.to(DEVICE, memory_format=torch.channels_last), groups, n_train

def set_modes(m, kind):
    if kind == "full":
        m.train()
    elif kind == "partial":
        m.eval(); m.features[7].train()                            # frozen stages in eval(); no BatchNorm here, so this only switches off stochastic depth
    else:
        m.eval()                                                   # LoRA: the whole backbone is frozen

def fit(kind, pos, seed, epochs, batch, bench=0):
    """Train one model on the train tiles `pos` (positions in the train split). bench > 0: time that many steps (after 2 warm-up steps) and stop."""
    m, groups, n_train = build(kind, seed)
    set_modes(m, kind)
    gidx = TR_IDX[pos.to(DEVICE)]
    n_tiles, batch = len(gidx), min(batch, len(gidx))
    spe = max(1, n_tiles // batch)                                  # drop_last
    total = epochs * spe
    warm = max(1, int(WARMUP * total))
    opt = torch.optim.AdamW(groups, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    params = [p for g in groups for p in g["params"]]
    gen = torch.Generator().manual_seed(seed)                       # batch order and augmentation
    step_times, last_loss, step = [], float("nan"), 0
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(); t0 = time.time()
    for ep in range(epochs):
        order = torch.randperm(n_tiles, generator=gen).to(DEVICE)
        loss_sum = torch.zeros((), device=DEVICE)
        for i in range(spe):
            if bench:
                sync(); ts = time.time()
            b = gidx[order[i * batch:(i + 1) * batch]]
            xb, yb = prep(XU8[b], gen), YG[b]
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                loss = F.cross_entropy(m(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            scaler.step(opt); scaler.update(); sched.step()
            loss_sum += loss.detach(); step += 1
            if bench:
                sync(); step_times.append(time.time() - ts)
                if step >= bench + 2:
                    break
        last_loss = float(loss_sum) / spe
        if bench and step >= bench + 2:
            break
    sync(); secs = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else None
    return m, dict(trainable_params=n_train, seconds=secs, train_loss=last_loss, steps=step, batch=batch, peak_mib=peak, step_times=step_times)

@torch.no_grad()
def test_acc(m, bs=256):
    m.eval()
    right = 0
    for i in range(0, len(TE_IDX), bs):
        b = TE_IDX[i:i + bs]
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            right += (m(prep(XU8[b])).argmax(1) == YG[b]).sum().item()
    return right / len(TE_IDX)
''')
n.md("""
## Probe: the frozen features, cached once

The probe never changes the backbone, so the features of every train and test tile are computed **once** (a `no_grad` pass in `eval()` mode, no augmentation) and every probe run, at every size and seed, trains only `Linear(768, 10)` on the cached 768-number vectors. The 1 % and 10 % subsets are inside the 100 % set, so one pass covers all three sizes (the same features each size would give). The head trains for a fixed 500 steps (batch 128, AdamW lr 2e-3, weight decay 0.05, warm-up + cosine). A probe run's seconds = its head training time + its share of the feature pass.
""")
n.code("""
PROBE_STEPS, PROBE_LR, PROBE_BATCH = 500, 2e-3, 128
t0 = time.time()
bb_model = convnext_tiny(weights=None)
if PRE_SD is not None:
    bb_model.load_state_dict(PRE_SD)
bb_model = nn.Sequential(bb_model.features, bb_model.avgpool, bb_model.classifier[0], bb_model.classifier[1]).to(DEVICE, memory_format=torch.channels_last).eval()

@torch.no_grad()
def features(idx, bs=256):
    out = []
    for i in range(0, len(idx), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            out.append(bb_model(prep(XU8[idx[i:i + bs]])).float())
    return torch.cat(out)

sync(); FT_TR = features(TR_IDX); FT_TE = features(TE_IDX); sync()
FEAT_S = time.time() - t0
del bb_model; torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
print(f"features: train {tuple(FT_TR.shape)}, test {tuple(FT_TE.shape)} in {FEAT_S:.1f} s ({(len(TR_IDX) + len(TE_IDX)) / FEAT_S:.0f} tiles/s forward only)")

def probe_run(pos, seed):
    seed_everything(seed)
    head = nn.Linear(768, NC).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=PROBE_LR, weight_decay=WD)
    warm = max(1, int(WARMUP * PROBE_STEPS))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / PROBE_STEPS))))
    gen = torch.Generator().manual_seed(seed)
    pos_d = pos.to(DEVICE); fx, fy = FT_TR[pos_d], YG[TR_IDX[pos_d]]
    bs, step = min(PROBE_BATCH, len(fx)), 0
    sync(); t0 = time.time()
    while step < PROBE_STEPS:
        order = torch.randperm(len(fx), generator=gen).to(DEVICE)
        for i in range(max(1, len(fx) // bs)):
            b = order[i * bs:(i + 1) * bs]
            loss = F.cross_entropy(head(fx[b]), fy[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); step += 1
            if step >= PROBE_STEPS:
                break
    sync(); secs = time.time() - t0
    with torch.no_grad():
        acc = (head(FT_TE).argmax(1) == YG[TE_IDX]).float().mean().item()
    return acc, dict(trainable_params=sum(p.numel() for p in head.parameters()), seconds=secs + FEAT_S * len(pos) / len(TR_IDX), train_loss=float(loss.detach()), steps=step, batch=bs)
assert sum(p.numel() for p in nn.Linear(768, NC).parameters()) == FORMULA["probe"]
tick("probe features cached")
""")
n.md("""
## Budget: batch size, speed of each method, epochs and seeds

1. **Batch.** Try a training step of the full fine-tune and of LoRA at 256, 192, 128, 96, 64 (an out-of-memory error means: try the next smaller); keep the first size that fits both with a margin. The 1 % cell has only 216 tiles, so its batch is capped at 32.
2. **Speed.** Time 4 steps (after 2 warm-up steps) of each method at that batch: seconds per tile, forward + backward + optimizer step + resize + augmentation. The same for the forward-only test pass.
3. **Plan.** Fixed by design: 20 / 8 / 4 epochs at 1 % / 10 % / 100 % and 3 / 3 / 1 seeds. The estimate (from the measured speed) is printed before anything runs.
""")
n.code("""
METHODS = ["probe", "partial", "lora", "full"]
TRAINED = ["partial", "lora", "full"]
bench_pos = POS["100%"][:2048] if not SMOKE else POS["100%"][:64]
BATCH_BIG = 8 if SMOKE else None
if not SMOKE:
    for cand in (256, 192, 128, 96, 64):
        try:
            peaks = []
            for kind in ("full", "lora"):
                m, r = fit(kind, bench_pos, 99, 1, cand, bench=1)
                peaks.append(r["peak_mib"]); del m
                torch.cuda.empty_cache()
            total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
            print(f"batch {cand}: peak {max(peaks):.0f} MiB of {total_mib:.0f} MiB")
            if max(peaks) < 0.85 * total_mib:
                BATCH_BIG = cand; break
        except torch.OutOfMemoryError:
            print(f"batch {cand}: out of memory"); torch.cuda.empty_cache()
    assert BATCH_BIG, "no batch size fits"
BATCH_SMALL = min(BATCH_BIG, 8 if SMOKE else 32)
BATCH_OF = {"1%": BATCH_SMALL, "10%": BATCH_BIG, "100%": BATCH_BIG}
print("batch for 10 % and 100 %:", BATCH_BIG, "| for 1 %:", BATCH_SMALL)

SEC_PER_TILE, PEAK = {}, {}
fit("full", bench_pos, 99, 1, BATCH_BIG, bench=1)                # warm-up of cuDNN / allocator, not timed
for kind in TRAINED:
    m, r = fit(kind, bench_pos, 99, 1, BATCH_BIG, bench=1 if SMOKE else 4)
    st = r["step_times"][2:] or r["step_times"]                  # drop the 2 warm-up steps
    SEC_PER_TILE[kind] = statistics.median(st) / r["batch"]
    PEAK[kind] = r["peak_mib"]
    print(f"  {kind:8s} {1000 * statistics.median(st):7.0f} ms per step of {r['batch']} = {1000 * SEC_PER_TILE[kind]:.2f} ms per tile -> {1 / SEC_PER_TILE[kind]:.0f} tiles/s"
          + (f", peak {PEAK[kind]:.0f} MiB" if PEAK[kind] else ""))
    del m
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
t0 = time.time(); test_acc(build("partial", 99)[0]); sync()      # one forward-only pass over the test tiles (includes building a model: an upper bound)
EVAL_S = 2.0 if SMOKE else max(1.0, time.time() - t0 - 1.5)
OVERHEAD_S = 2.5                                                  # model construction + weight copy per run
print(f"test pass about {EVAL_S:.1f} s per run, run overhead {OVERHEAD_S} s")
""")
n.code("""
N_TR = {k: len(p) for k, p in POS.items()}

def cost_s(kind, size, epochs, seeds=1):
    f = 1.5 if size == "1%" else 1.0                              # small batches are less efficient
    return seeds * (f * SEC_PER_TILE[kind] * N_TR[size] * epochs + EVAL_S + OVERHEAD_S)

if SMOKE:
    EPOCHS = {"1%": 1, "10%": 1, "100%": 1}
    SEEDS = {"1%": [0, 1], "10%": [0, 1], "100%": [0]}
else:
    SEEDS = {"1%": [0, 1, 2], "10%": [0, 1, 2], "100%": [0]}       # fixed by design: the same plan on every T4
    EPOCHS = {"1%": 20, "10%": 8, "100%": 4}
plan = {k: sum(cost_s(m, k, EPOCHS[k], len(SEEDS[k])) for m in TRAINED) for k in SIZES}
print("PLAN  epochs per size:", EPOCHS, "| seeds per size:", SEEDS)
print("      batch:", BATCH_OF, "| lr head", LR_HEAD, "| backbone", LR_BB, "| LoRA", LR_LORA, "| weight decay", WD, "| warm-up", WARMUP)
print("      estimated training seconds (partial + LoRA + full):", {k: round(v) for k, v in plan.items()}, "| total", round(sum(plan.values())), "s =", round(sum(plan.values()) / 60, 1), "min")
print("      per method (all sizes, all seeds, min):", {m: round(sum(cost_s(m, k, EPOCHS[k], len(SEEDS[k])) for k in SIZES) / 60, 1) for m in TRAINED})
tick("plan ready")
""")
n.md("""
## The runs

Pass 1 = seed 0 of every cell (never skipped). Pass 2 = the extra seeds at 1 % and 10 %, smallest cells first.
""")
n.code("""
RESULTS_DIR = NB_DIR / "results"; RESULTS_DIR.mkdir(exist_ok=True)
TAG = "_smoke" if SMOKE else ""
RESULTS, SKIPPED = [], []

def one_run(kind, size, seed):
    pos = POS[size]
    if kind == "probe":
        acc, r = probe_run(pos, seed); epochs = None
    else:
        epochs = EPOCHS[size]
        m, r = fit(kind, pos, seed, epochs, BATCH_OF[size])
        acc = test_acc(m); del m
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    rec = dict(method=kind, size=size, n_train=len(pos), seed=seed, epochs=epochs, batch=r["batch"], steps=r["steps"], trainable_params=r["trainable_params"],
               seconds=r["seconds"], train_loss=r["train_loss"], test_acc=acc, device=str(DEVICE), smoke=SMOKE)
    RESULTS.append(rec)
    print(f"{size:>5} {kind:8s} seed {seed}: test {pct(acc)} %  train loss {r['train_loss']:.3f}  {r['seconds']:.1f} s  [{elapsed() / 60:.1f} min]", flush=True)

def pct(v):
    return f"{100 * v:.2f}"

# pass 1: one seed for every cell
for size in SIZES:
    for kind in METHODS:
        one_run(kind, size, SEEDS[size][0])
    tick(f"pass 1, size {size} done")
# pass 2: extra seeds
for size in ("1%", "10%"):
    for seed in SEEDS[size][1:]:
        for kind in METHODS:
            one_run(kind, size, seed)
    tick(f"pass 2, size {size} done")
""")
n.md("""
## Table: test accuracy per method and size

Mean and 95 % t-interval over the seeds that ran; **n is printed in every cell**. With n = 1 there is no interval (shown as `n=1, no CI`), so a 100 % difference between two methods with n = 1 is a pointer, not a finding. Trainable parameters are the asserted counts; seconds are the training time of one run (probe: head + share of the feature pass; test pass excluded).
""")
n.code("""
CELLS = {}
for m in METHODS:
    for s in SIZES:
        runs = [r for r in RESULTS if r["method"] == m and r["size"] == s]
        accs = [r["test_acc"] for r in runs]
        c = mean_ci(accs)
        CELLS[f"{m}|{s}"] = dict(method=m, size=s, n=c["n"], seeds=[r["seed"] for r in runs], mean=c["mean"], half=None if c["n"] < 2 else c["half"],
                                 lo=None if c["n"] < 2 else c["lo"], hi=None if c["n"] < 2 else c["hi"], trainable_params=runs[0]["trainable_params"],
                                 seconds_per_run=statistics.mean(r["seconds"] for r in runs), epochs=runs[0]["epochs"], batch=runs[0]["batch"], test_accs=accs)
def cell_txt(c):
    return f"{100 * c['mean']:.2f} +/- {100 * c['half']:.2f} (n={c['n']})" if c["n"] > 1 else f"{100 * c['mean']:.2f} (n=1, no CI)"
print(f"{'method':9s} {'trainable':>11s} | " + " | ".join(f"{s:>26s}" for s in SIZES) + " | seconds per run (1% / 10% / 100%)")
for m in METHODS:
    row = [CELLS[f"{m}|{s}"] for s in SIZES]
    print(f"{m:9s} {row[0]['trainable_params']:>11,} | " + " | ".join(f"{cell_txt(c):>26s}" for c in row) + " | " + " / ".join(f"{c['seconds_per_run']:.0f}" for c in row))
fewer = {k: v["n"] for k, v in CELLS.items() if v["n"] < len(SEEDS[v["size"]])}
print("\\ncells with fewer seeds than planned:", fewer or "none", "| skipped runs:", len(SKIPPED))
""")
n.md("""
## Rung 6 and the final ladder (11.9)

Rung 6 is the method with the highest mean test accuracy at **100 %** of the training tiles. The rows for rungs 1 to 5 are copied into this notebook, as literal values, each with the experiment it comes from (4.7, 5.7, 7.8, 8.7 and 9.9). Rung 3+ is the Chapter 8 regularised MLP (not a numbered rung). Seeds differ between the rows (n is printed), so the gaps are read together with the intervals, not as paired differences.
""")
n.code(PRIOR_SRC + """
best100 = max(METHODS, key=lambda m: CELLS[f"{m}|100%"]["mean"])
b = CELLS[f"{best100}|100%"]
LADDER = [dict(r, mean=r["mean"], half=r["half"]) for r in PRIOR]
desc = f"convnext_tiny ImageNet-pretrained, {best100}, " + (f"{b['epochs']} epochs, " if b["epochs"] else "cached features, ") + "100 % of train"
LADDER.append(dict(rung="6", model=desc, mean=b["mean"], half=b["half"], n=b["n"], source="results/e11_8.json (this notebook, cell " + best100 + "|100%)"))
print(f"{'rung':>4s}  {'model':62s} {'test acc %':>16s} {'n':>3s}  source")
for r in LADDER:
    acc = f"{100 * r['mean']:.2f}" + (f" +/- {100 * r['half']:.2f}" if r["half"] is not None and r["half"] == r["half"] else " (no CI)")
    print(f"{r['rung']:>4s}  {r['model']:62s} {acc:>16s} {str(r['n']) if r['n'] else '?':>3s}  {r['source']}")
prev = max(r["mean"] for r in PRIOR if r["rung"] in ("4", "5a", "5b"))
print(f"\\nrung 6 minus the best of rungs 4 and 5: {100 * (b['mean'] - prev):+.2f} points (rung 6 n={b['n']}"
      + (f", +/- {100 * b['half']:.2f}" if b['half'] else ", no interval") + ")")
print("best method at 100 %:", best100, "| per size winner:", {s: max(METHODS, key=lambda m: CELLS[f"{m}|{s}"]["mean"]) for s in SIZES})
""")
n.code("""
OUT = dict(experiment="11.8 + 11.9", smoke=SMOKE, backbone="torchvision convnext_tiny IMAGENET1K_V1" if not SMOKE else "convnext_tiny random weights (SMOKE)", input_size=SIZE,
           epochs=EPOCHS, seeds_planned=SEEDS, batch=BATCH_OF, lr=dict(head=LR_HEAD, backbone=LR_BB, lora=LR_LORA, probe=PROBE_LR), weight_decay=WD, warmup_frac=WARMUP, clip=CLIP,
           probe_steps=PROBE_STEPS, amp="fp16+GradScaler" if AMP else "off (SMOKE on CPU)", n_train=N_TR, sec_per_tile_measured=SEC_PER_TILE, feature_pass_s=FEAT_S,
           skipped_runs=SKIPPED, cells=CELLS, ladder=LADDER, rung6=dict(method=best100, **{k: b[k] for k in ("mean", "half", "n")}),
           results=RESULTS, total_minutes=elapsed() / 60, torch=torch.__version__,
           gpu=torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None)
path = RESULTS_DIR / ("e11_8_smoke.json" if SMOKE else "e11_8.json")
path.write_text(json.dumps(OUT, indent=1, default=lambda o: None))
print("saved", path, f"| total {OUT['total_minutes']:.1f} min")
print(json.dumps({k: OUT[k] for k in ("epochs", "seeds_planned", "batch", "cells", "rung6", "skipped_runs", "total_minutes")}, indent=1, default=lambda o: None))
print("\\nVERDICT:", "; ".join(f"{s}: best {max(METHODS, key=lambda m: CELLS[f'{m}|{s}']['mean'])} {100 * max(CELLS[f'{m}|{s}']['mean'] for m in METHODS):.2f} %" for s in SIZES)
      + f"; rung 6 = {best100} at 100 % = {100 * b['mean']:.2f} %" + (" (SMOKE mode: random weights, 1 epoch, tiny subsets: not a result.)" if SMOKE else ""))
""")
n.md("""
## What this means

Read the table by columns. At 1 % the cells have the widest intervals and the probe and LoRA usually lose the least from lack of data; at 100 % the methods that move more of the backbone have the data to use it. A method wins a size only if its interval is clear of the next one (where n >= 2); with n = 1 at 100 % the ordering is a pointer. Rung 6 is the best 100 % row: its gap to rungs 4 and 5 is the price and the prize of borrowing a backbone trained on ImageNet, paid in seconds (see the seconds column) and in parameters (see the trainable column). All settings (learning rates, epochs, batch) were fixed in advance by the lessons, not tuned on the test tiles; a method that needs its own learning rate could rank differently with a search.
""")
out = ROOT / "repo" / "experiments" / "e11_8.ipynb"
n.save(out)

# the exec copy: the same cells behind the helper cell of e_runs/e9_9_in.ipynb (copied verbatim)
ref = json.loads((RUNS / "e9_9_in.ipynb").read_text(encoding="utf-8"))
nb = json.loads(out.read_text(encoding="utf-8"))
nb["cells"].insert(0, ref["cells"][0])
nb["metadata"] = ref["metadata"]
(RUNS / "e11_8_in.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("ok", len(n.cells), "cells")
