"""CPU-only tests on synthetic data (no dataset, no GPU). Run: pytest -q"""
import os

os.environ.setdefault("TW_DEVICE", "cpu")

import pytest
import torch

from torchwheel import Trainer, TrainConfig, mean_ci, run
from torchwheel.data import TensorBatches, channel_stats, flip_rot90, stratified_split, subsample
from torchwheel.models import LADDER, CharModel, Logistic, build_model, count_params
from torchwheel.optim import Combined, warmup_cosine
from torchwheel.stats import paired_diff_ci


def test_mean_ci_known_values():
    r = mean_ci([1.0, 2.0, 3.0])
    assert r["mean"] == 2.0
    assert abs(r["half"] - 4.303 * 1.0 / 3**0.5) < 1e-9
    assert paired_diff_ci([1, 2, 3], [2, 3, 4])["mean"] == 1


@pytest.mark.parametrize("name", list(LADDER))
def test_ladder_shapes(name):
    m = build_model(name)
    out = m(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 10)
    assert hasattr(m, "head")


def test_logistic_param_count_by_hand():
    # 3·64·64 inputs × 10 classes + 10 biases
    assert count_params(Logistic()) == 3 * 64 * 64 * 10 + 10


def test_char_model_both_modes():
    idx = torch.randint(0, 27, (4, 8))
    assert CharModel(27).forward(idx).shape == (4, 27)
    assert CharModel(27, n_blocks=2).forward(idx).shape == (4, 27)


def _toy(n=600, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    x = torch.zeros(n, 3, 64, 64, dtype=torch.uint8)
    for c in range(10):  # each class lights a different 6×64 stripe
        x[y == c, :, c * 6:(c + 1) * 6, :] = 200
    noise = torch.randint(0, 40, x.shape, generator=g, dtype=torch.uint8)
    return x + noise, y


def test_trainer_learns_and_logs(tmp_path):
    x, y = _toy()
    sp = stratified_split(y)
    mean, std = channel_stats(x[sp["train"]])
    tr = TensorBatches(x[sp["train"]], y[sp["train"]], mean, std, 64, shuffle=True)
    va = TensorBatches(x[sp["val"]], y[sp["val"]], mean, std, 256)
    cfg = TrainConfig(epochs=3, lr=1e-3, warmup_frac=0.1, log_grad_norm=True)
    res = Trainer(Logistic(), cfg, device="cpu", log_path=tmp_path / "r.jsonl").fit(tr, va)
    assert res["final"]["acc"] > 0.9
    assert "grad_norm_mean" in res["history"][0]
    assert (tmp_path / "r.jsonl").read_text().count("\n") == 1


def test_same_seed_same_result():
    x, y = _toy()
    mean, std = channel_stats(x)
    runs = []
    for _ in range(2):
        tr = TensorBatches(x, y, mean, std, 64, shuffle=True, seed=1)
        runs.append(run(lambda: build_model("mlp", hidden=(32,)), TrainConfig(epochs=1, seed=1),
                        tr, device="cpu")["history"][0]["train_loss"])
    assert runs[0] == runs[1]


def test_split_is_stratified_and_disjoint():
    _, y = _toy(1000)
    sp = stratified_split(y)
    a, b, c = map(set, (sp["train"], sp["val"], sp["test"]))
    assert not (a & b or a & c or b & c) and len(a | b | c) == 1000
    for cls in range(10):
        n_cls = (y == cls).sum().item()
        assert abs(sum(y[i].item() == cls for i in sp["train"]) - 0.8 * n_cls) <= 1
    assert len(subsample(sp["train"], y, 0.1)) < 0.2 * len(sp["train"])


def test_flip_rot90_is_per_sample():
    x = torch.arange(16 * 3 * 4 * 4, dtype=torch.float32).view(16, 3, 4, 4)
    out = flip_rot90(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape
    changed = [(not torch.equal(out[i], x[i])) for i in range(16)]
    assert any(changed) and not all(changed)  # some images transformed, some not


def test_combined_optimizer_with_schedule():
    m = build_model("mlp", hidden=(16,))
    o = Combined([torch.optim.AdamW(m.body.parameters(), lr=1e-2),
                  torch.optim.AdamW(m.head.parameters(), lr=1e-2)])
    s = warmup_cosine(o, total_steps=10, warmup_steps=2)
    lrs = []
    for _ in range(10):
        m(torch.randn(2, 3, 64, 64)).sum().backward()
        o.step()
        o.zero_grad()
        s.step()
        lrs.append(o.optimizers[1].param_groups[0]["lr"])
    assert lrs[0] == pytest.approx(1e-2) and lrs[-1] < 1e-3


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="torch.optim.Muon needs torch >= 2.9")
def test_muon_steps():
    from torchwheel.optim import build_optimizer
    m = build_model("mlp", hidden=(16,))
    o = build_optimizer(m, "muon", lr=1e-3, muon_lr=0.02)
    m(torch.randn(2, 3, 64, 64)).sum().backward()
    o.step()


def test_checkpoint_roundtrip(tmp_path):
    m = Logistic()
    t = Trainer(m, TrainConfig(), device="cpu")
    t.save(tmp_path / "c.pt")
    w = m.head.weight.detach().clone()
    with torch.no_grad():
        m.head.weight.zero_()
    t.load(tmp_path / "c.pt")
    assert torch.equal(m.head.weight, w)


def test_split_matches_course_recipe():
    # the lesson recipe: per class, torch.randperm with Generator(0), 80/10/10, class after class
    y = torch.arange(10).repeat_interleave(50)
    sp = stratified_split(y)
    g = torch.Generator().manual_seed(0)
    want = []
    for k in range(10):
        idx = (y == k).nonzero().flatten()
        want += idx[torch.randperm(50, generator=g)][:40].tolist()
    assert sp["train"] == want
    assert [len(sp[k]) for k in ("train", "val", "test")] == [400, 50, 50]
    assert stratified_split(y) == sp and stratified_split(y, seed=1) != sp
