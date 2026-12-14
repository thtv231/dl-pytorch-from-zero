"""EuroSAT RGB data: load once into a uint8 tensor cache, fixed stratified split,
train-only normalisation, a fast in-memory batch loader, and batch augmentation.

EuroSAT (Helber et al., MIT licence): 27,000 Sentinel-2 RGB tiles, 64×64, 10 classes.
Folder layout after unzipping: <root>/<ClassName>/<ClassName>_<k>.jpg
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]


def find_image_root(root: str | Path) -> Path:
    """Return the folder that directly contains the 10 class folders."""
    root = Path(root)
    for cand in [root, *root.rglob("*")]:
        if cand.is_dir() and all((cand / c).is_dir() for c in CLASSES):
            return cand
    raise FileNotFoundError(f"no EuroSAT class folders under {root}")


def load_eurosat(root: str | Path, cache: str | Path | None = None, per_class: int | None = None):
    """Return (x uint8 N×3×64×64, y int64 N). Cached as a .pt file after the first read."""
    cache = Path(cache) if cache else None
    if cache and cache.exists():
        d = torch.load(cache, weights_only=True)
        x, y = d["x"], d["y"]
    else:
        from PIL import Image

        img_root = find_image_root(root)
        xs, ys = [], []
        for ci, c in enumerate(CLASSES):
            for f in sorted((img_root / c).glob("*.jpg"), key=lambda p: p.name):   # string order, as in the lessons
                xs.append(np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8))
                ys.append(ci)
        x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()
        y = torch.tensor(ys, dtype=torch.int64)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"x": x, "y": y}, cache)
    if per_class:
        keep = torch.cat([torch.nonzero(y == c).flatten()[:per_class] for c in range(len(CLASSES))])
        x, y = x[keep], y[keep]
    return x, y


def stratified_split(y: torch.Tensor, fracs=(0.8, 0.1, 0.1), seed: int = 0) -> dict:
    """The course split (Lesson 4.3): each class is shuffled alone with torch.randperm
    (torch.Generator, `seed`) and cut with the same fractions, 80/10/10 by default.
    Independent of the training seed. Returns index lists, class after class (the lesson's
    order, not sorted). Old numpy 70/15/15 behaviour: stratified_split_numpy."""
    g = torch.Generator().manual_seed(seed)
    out = {"train": [], "val": [], "test": []}
    for c in torch.unique(y).tolist():
        idx = torch.nonzero(y == c).flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        n = len(idx)
        n_tr, n_va = round(n * fracs[0]), round(n * fracs[1])
        out["train"] += idx[:n_tr].tolist()
        out["val"] += idx[n_tr:n_tr + n_va].tolist()
        out["test"] += idx[n_tr + n_va:].tolist()
    return out


def stratified_split_numpy(y: torch.Tensor, fracs=(0.7, 0.15, 0.15), seed: int = 0) -> dict:
    """Earlier reference split (numpy shuffle, 70/15/15). Kept only for old results."""
    g = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    for c in torch.unique(y).tolist():
        idx = torch.nonzero(y == c).flatten().numpy()
        g.shuffle(idx)
        n_tr = int(round(fracs[0] * len(idx)))
        n_va = int(round(fracs[1] * len(idx)))
        out["train"] += idx[:n_tr].tolist()
        out["val"] += idx[n_tr:n_tr + n_va].tolist()
        out["test"] += idx[n_tr + n_va:].tolist()
    return {k: sorted(v) for k, v in out.items()}


def save_split(split: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps({k: v for k, v in split.items()}))


def load_split(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def subsample(idx: list[int], y: torch.Tensor, frac: float, seed: int = 0) -> list[int]:
    """Stratified fraction of a split (data-size curves). At least 1 per class."""
    if frac >= 1:
        return list(idx)
    g = np.random.default_rng(seed)
    idx = np.asarray(idx)
    yy = y[idx].numpy()
    keep = []
    for c in np.unique(yy):
        sub = idx[yy == c]
        g.shuffle(sub)
        keep += sub[:max(1, int(round(frac * len(sub))))].tolist()
    return sorted(keep)


def channel_stats(x_uint8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean/std in [0,1] units. Call on TRAIN images only (Ch4 leak #1)."""
    x = x_uint8.float() / 255
    return x.mean((0, 2, 3)), x.std((0, 2, 3))


class TensorBatches:
    """In-memory loader: tensors stay (optionally) on the device, batches are index
    slices. Same contract as a DataLoader: iterate → (x float normalised, y)."""

    def __init__(self, x_uint8, y, mean, std, batch_size=256, shuffle=False, device="cpu",
                 augment=None, seed=0, drop_last=False):
        self.x = x_uint8.to(device)
        self.y = y.to(device)
        self.mean = mean.view(1, -1, 1, 1).to(device)
        self.std = std.view(1, -1, 1, 1).to(device)
        self.bs, self.shuffle, self.augment, self.drop_last = batch_size, shuffle, augment, drop_last
        self.g = torch.Generator().manual_seed(seed)

    def __len__(self):
        n = len(self.y)
        return n // self.bs if self.drop_last else (n + self.bs - 1) // self.bs

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, generator=self.g) if self.shuffle else torch.arange(n)
        order = order.to(self.x.device)
        for i in range(len(self)):
            b = order[i * self.bs:(i + 1) * self.bs]
            x = self.x[b].float().div_(255)
            if self.augment is not None:
                x = self.augment(x, self.g)
            yield (x - self.mean) / self.std, self.y[b]


def flip_rot90(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Per-sample random horizontal flip + rotation by k·90°. Satellite tiles have no
    'up', so these keep the label. (Per sample: a batch-level transform would apply the
    SAME random choice to every image in the batch.)"""
    n = len(x)
    flip = torch.rand(n, generator=g) < 0.5
    k = torch.randint(0, 4, (n,), generator=g)
    flip, k = flip.to(x.device), k.to(x.device)
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, (2, 3))
    return out
