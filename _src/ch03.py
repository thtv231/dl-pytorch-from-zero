"""Source of repo/ch03/ch03.ipynb — Chapter 3: training loop by hand, then nn.Module and optimizers. Build: py -3.12 repo/_src/ch03.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md("""
# Chapter 3: The training loop by hand, then nn.Module and optimizers

One step = forward, loss, backward, update, zero the gradients. First with raw tensors, then with the PyTorch tools that wrap each job.
""")
n.code("""
import torch
import torch.nn as nn

print("torch", torch.__version__)
""")

# ---- 3.2 raw tensors ----------------------------------------------------------------
n.md("## 3.2 Linear regression with raw tensors")
n.code("""
torch.manual_seed(0)
x = torch.rand(100, 1)                     # 100 points in [0, 1]
y = 2 * x + 1 + 0.1 * torch.randn(100, 1)  # true line plus small noise
print(x.shape, y.shape)
print(x[:3].flatten(), y[:3].flatten())
""")
n.code("""
w = torch.zeros(1, requires_grad=True)   # slope, starts at 0
b = torch.zeros(1, requires_grad=True)   # intercept, starts at 0
lr = 0.5
pred = x * w + b
print(pred.shape, ((pred - y) ** 2).mean().item())  # loss before any training
""")
n.code("""
for step in range(1, 101):
    loss = ((x * w + b - y) ** 2).mean()   # 1-2: forward + MSE loss
    loss.backward()                        # 3: gradients
    with torch.no_grad():                  # 4: step, not tracked
        for p in (w, b):
            p -= lr * p.grad
            p.grad.zero_()                 # 5: zero the gradients
    if step % 20 == 0:
        print(step, round(loss.item(), 5))
""")
n.code("""
print("w =", round(w.item(), 4), "(true 2)")
print("b =", round(b.item(), 4), "(true 1)")
""")

# ---- 3.3 nn.Module -------------------------------------------------------------------
n.md("## 3.3 nn.Module and parameters, counted by hand")
n.code("""
class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(1, 1)   # 1 weight + 1 bias

    def forward(self, x):
        return self.lin(x)

torch.manual_seed(0)
model = LinearModel()
print(model)
""")
n.code("""
for name, p in model.named_parameters():
    print(name, tuple(p.shape))
print("by hand:", 1 + 1)
print("numel  :", sum(p.numel() for p in model.parameters()))
""")
n.code("""
mlp = nn.Sequential(nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 1))
for name, p in mlp.named_parameters():
    print(name, tuple(p.shape))
""")
n.code("""
print("by hand: 8 + 8 + 8 + 1 =", 8 + 8 + 8 + 1)   # w1, b1, w2, b2
print("numel  :", sum(p.numel() for p in mlp.parameters()))
""")

# ---- 3.4 optimizers ------------------------------------------------------------------
n.md("## 3.4 Optimizers as update rules")
n.code("""
torch.manual_seed(1)
m1 = nn.Linear(1, 1)
m2 = nn.Linear(1, 1)
m2.load_state_dict(m1.state_dict())   # same starting weights
print(torch.equal(m1.weight, m2.weight), torch.equal(m1.bias, m2.bias))
print(m1.weight.item(), m1.bias.item())
""")
n.code("""
# manual step on m1: p -= lr * p.grad
loss1 = ((m1(x) - y) ** 2).mean()
loss1.backward()
with torch.no_grad():
    for p in m1.parameters():
        p -= 0.1 * p.grad
print(m1.weight.item(), m1.bias.item())
""")
n.code("""
# the same step with torch.optim.SGD on m2
opt = torch.optim.SGD(m2.parameters(), lr=0.1)
loss2 = ((m2(x) - y) ** 2).mean()
loss2.backward()
opt.step()
print(m2.weight.item(), m2.bias.item())
""")
n.code("""
print("weight equal:", torch.equal(m1.weight, m2.weight))
print("bias equal  :", torch.equal(m1.bias, m2.bias))
print("allclose    :", torch.allclose(m1.weight, m2.weight) and torch.allclose(m1.bias, m2.bias))
""")

# ---- 3.5 train/eval ------------------------------------------------------------------
n.md("## 3.5 train() vs eval() and honest evaluation")
n.code("""
g = torch.Generator().manual_seed(0)
perm = torch.randperm(100, generator=g)    # fixed shuffle
tr, va = perm[:80], perm[80:]
x_tr, y_tr, x_va, y_va = x[tr], y[tr], x[va], y[va]
print(x_tr.shape, x_va.shape)
""")
n.code("""
torch.manual_seed(0)
model = LinearModel()
opt = torch.optim.SGD(model.parameters(), lr=0.5)
for step in range(100):
    loss = ((model(x_tr) - y_tr) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
print("last train-step loss:", round(loss.item(), 5))
""")
n.code("""
model.eval()
with torch.no_grad():   # no graph needed for evaluation
    train_loss = ((model(x_tr) - y_tr) ** 2).mean().item()
    val_loss = ((model(x_va) - y_va) ** 2).mean().item()
print("train loss:", round(train_loss, 5))
print("val loss  :", round(val_loss, 5))
""")
n.code("""
torch.manual_seed(0)
drop = nn.Dropout(p=0.5)
v = torch.ones(8)
drop.train()
print("train:", drop(v))   # about half zeroed, the rest scaled by 2
drop.eval()
print("eval :", drop(v))   # identity
""")

# ---- 3.6 Trainer ---------------------------------------------------------------------
n.md("## 3.6 Refactor into a small Trainer (v1)")
n.code("""
class Trainer:
    def __init__(self, model, loss_fn, optimizer):
        self.model, self.loss_fn, self.opt = model, loss_fn, optimizer
        self.history = []

    @torch.no_grad()
    def evaluate(self, xy):
        self.model.eval()
        xb, yb = xy
        return self.loss_fn(self.model(xb), yb).item()

    def fit(self, train_xy, val_xy, epochs):
        xb, yb = train_xy
        for epoch in range(1, epochs + 1):
            self.model.train()
            loss = self.loss_fn(self.model(xb), yb)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.history.append({"epoch": epoch, "train_loss": self.evaluate(train_xy),
                                 "val_loss": self.evaluate(val_xy)})
""")
n.code("""
torch.manual_seed(0)
model = LinearModel()
opt = torch.optim.SGD(model.parameters(), lr=0.5)
trainer = Trainer(model, nn.MSELoss(), opt)
trainer.fit((x_tr, y_tr), (x_va, y_va), epochs=100)
print(len(trainer.history), "rows")
print(trainer.history[-1])
""")

# ---- 3.7 experiment ------------------------------------------------------------------
n.md("## 3.7 Experiment: manual loop vs nn.Module loop")
n.code("""
w0, b0 = 0.3, -0.2   # one shared starting point
w = torch.tensor([w0], requires_grad=True)
b = torch.tensor([b0], requires_grad=True)
for _ in range(100):
    loss = ((x * w + b - y) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        for p in (w, b):
            p -= 0.5 * p.grad
            p.grad.zero_()
print("manual loss:", round(loss.item(), 6), w.item(), b.item())
""")
n.code("""
lin = nn.Linear(1, 1)
with torch.no_grad():
    lin.weight.fill_(w0)
    lin.bias.fill_(b0)
opt = torch.optim.SGD(lin.parameters(), lr=0.5)
for _ in range(100):
    loss_nn = nn.functional.mse_loss(lin(x), y)
    opt.zero_grad()
    loss_nn.backward()
    opt.step()
print("module loss:", round(loss_nn.item(), 6), lin.weight.item(), lin.bias.item())
""")
n.code("""
dw = abs(w.item() - lin.weight.item())
db = abs(b.item() - lin.bias.item())
print("final loss difference:", abs(loss.item() - loss_nn.item()))
print("max |param diff|:", max(dw, db))
print("agree to 6 decimals:", max(dw, db) < 1e-6)
""")

out = Path(__file__).resolve().parent.parent / "ch03" / "ch03.ipynb"
n.save(out)
print("wrote", out, len(n.cells), "cells")
