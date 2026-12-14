"""Every model on the course's accuracy ladder (EuroSAT, 3×64×64, 10 classes),
plus the character model of Ch10. Each model's classifier is called `head`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

IN_SHAPE = (3, 64, 64)
N_CLASSES = 10


def count_params(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# ---- rung 1–3: no spatial structure ------------------------------------------
class Logistic(nn.Module):
    def __init__(self, in_shape=IN_SHAPE, n_classes=N_CLASSES):
        super().__init__()
        d = in_shape[0] * in_shape[1] * in_shape[2]
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        return self.head(x.flatten(1))


class MLP(nn.Module):
    def __init__(self, in_shape=IN_SHAPE, hidden=(512, 256), n_classes=N_CLASSES,
                 dropout=0.0, norm: str | None = None, act: str = "relu"):
        super().__init__()
        d = in_shape[0] * in_shape[1] * in_shape[2]
        layers: list[nn.Module] = []
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if norm == "batch":
                layers.append(nn.BatchNorm1d(h))
            elif norm == "layer":
                layers.append(nn.LayerNorm(h))
            elif norm == "rms":
                layers.append(nn.RMSNorm(h))
            layers.append(nn.GELU() if act == "gelu" else nn.ReLU())
            if dropout:
                layers.append(nn.Dropout(dropout))
            d = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        return self.head(self.body(x.flatten(1)))


# ---- rung 4–5: convolutions ---------------------------------------------------
class SmallCNN(nn.Module):
    """conv-bn-relu ×2 + pool, three stages: 64→32→16→8."""

    def __init__(self, widths=(32, 64, 128), n_classes=N_CLASSES):
        super().__init__()
        blocks, c = [], 3
        for w in widths:
            blocks += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c = w
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(c, n_classes)

    def forward(self, x):
        return self.head(self.body(x).mean((2, 3)))


class BasicBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(c_out)
        self.short = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + self.short(x))


class ResNetMini(nn.Module):
    def __init__(self, widths=(32, 64, 128), blocks_per_stage=2, n_classes=N_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU())
        layers, c = [], widths[0]
        for i, w in enumerate(widths):
            for j in range(blocks_per_stage):
                layers.append(BasicBlock(c, w, stride=2 if (i > 0 and j == 0) else 1))
                c = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(c, n_classes)

    def forward(self, x):
        return self.head(self.body(self.stem(x)).mean((2, 3)))


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over channels for N×C×H×W tensors."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    """depthwise 7×7 → LayerNorm → 1×1 expand ×4 → GELU → 1×1 project, + residual."""

    def __init__(self, c, expand=4):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = nn.LayerNorm(c)
        self.pw1 = nn.Linear(c, expand * c)
        self.pw2 = nn.Linear(expand * c, c)

    def forward(self, x):
        y = self.dw(x).permute(0, 2, 3, 1)
        y = self.pw2(F.gelu(self.pw1(self.norm(y))))
        return x + y.permute(0, 3, 1, 2)


class ConvNeXtMini(nn.Module):
    def __init__(self, widths=(32, 64, 128), depths=(2, 2, 2), n_classes=N_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 2, 2), LayerNorm2d(widths[0]))  # 64→32
        stages, c = [], widths[0]
        for i, (w, d) in enumerate(zip(widths, depths)):
            if i > 0:
                stages += [LayerNorm2d(c), nn.Conv2d(c, w, 2, 2)]
                c = w
            stages += [ConvNeXtBlock(c) for _ in range(d)]
        self.body = nn.Sequential(*stages)
        self.norm = nn.LayerNorm(c)
        self.head = nn.Linear(c, n_classes)

    def forward(self, x):
        return self.head(self.norm(self.body(self.stem(x)).mean((2, 3))))


# ---- Ch10: attention -----------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, d, n_heads, causal=False):
        super().__init__()
        assert d % n_heads == 0
        self.h, self.causal = n_heads, causal
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.proj(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    """pre-norm transformer block: x + attn(norm(x)), x + mlp(norm(x))."""

    def __init__(self, d, n_heads, causal=False, mlp_ratio=4):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = Attention(d, n_heads, causal)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Linear(mlp_ratio * d, d))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class ViTMini(nn.Module):
    """64×64 image → 16×16 patches → 16 tokens + [CLS] → blocks → head."""

    def __init__(self, patch=16, d=128, depth=4, n_heads=4, n_classes=N_CLASSES, in_ch=3, img=64):
        super().__init__()
        self.patch = nn.Conv2d(in_ch, d, patch, patch)
        n = (img // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)
        self.blocks = nn.Sequential(*[Block(d, n_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos
        return self.head(self.norm(self.blocks(t))[:, 0])


class CharModel(nn.Module):
    """Next-character model. n_blocks=0 → embeddings + MLP over a fixed context (the
    Python & Math model, ported); n_blocks>0 → causal attention blocks."""

    def __init__(self, vocab, ctx=8, d=64, hidden=128, n_blocks=0, n_heads=4):
        super().__init__()
        self.ctx, self.n_blocks = ctx, n_blocks
        self.embed = nn.Embedding(vocab, d)
        if n_blocks == 0:
            self.body = nn.Sequential(nn.Linear(ctx * d, hidden), nn.Tanh())
            self.head = nn.Linear(hidden, vocab)
        else:
            self.pos_embed = nn.Embedding(ctx, d)
            self.blocks = nn.Sequential(*[Block(d, n_heads, causal=True) for _ in range(n_blocks)])
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, vocab)

    def forward(self, idx):  # idx: B×ctx → logits for the next char after the last position
        e = self.embed(idx)
        if self.n_blocks == 0:
            return self.head(self.body(e.flatten(1)))
        e = e + self.pos_embed(torch.arange(idx.shape[1], device=idx.device))
        return self.head(self.norm(self.blocks(e))[:, -1])


LADDER = {
    "logistic": Logistic,
    "mlp": MLP,
    "cnn": SmallCNN,
    "resnet_mini": ResNetMini,
    "convnext_mini": ConvNeXtMini,
    "vit_mini": ViTMini,
}


def build_model(name: str, **kw) -> nn.Module:
    return LADDER[name](**kw)
