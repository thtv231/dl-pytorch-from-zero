"""Source of repo/ch02/ch02.ipynb — Chapter 2: Autograd. Build: py -3.12 repo/_src/ch02.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md("""
# Chapter 2: Autograd: from your own engine to PyTorch's graph

You built a scalar `Value` class in NumPy. Here PyTorch does the same job on tensors.
""")
n.code("""
import math
import torch

print("torch", torch.__version__)
""")

# ---- 2.1 bridge --------------------------------------------------------------------
n.md("## 2.1 Your NumPy autograd, rebuilt as PyTorch's graph")
n.code("""
a = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(-2.0, requires_grad=True)
c = torch.tensor(5.0, requires_grad=True)
e = a * b
L = e + c
print(e.item(), L.item())
""")
n.code("""
L.backward()
print("a.grad", a.grad.item())
print("b.grad", b.grad.item())
print("c.grad", c.grad.item())
""")
n.code("""
print(type(L.grad_fn).__name__)             # the node that made L
print([type(f).__name__ for f, _ in L.grad_fn.next_functions])  # its parents: e's node and c
print([type(f).__name__ for f, _ in e.grad_fn.next_functions])  # e's parents: a and b
""")

# ---- 2.2 hand gradient ---------------------------------------------------------------
n.md("## 2.2 Hand gradient through a 3-node graph")
n.code("""
# L = a*b + c: d/da = b, d/db = a, d/dc = 1
print("hand:    ", b.item(), a.item(), 1.0)
print("autograd:", a.grad.item(), b.grad.item(), c.grad.item())
""")
n.code("""
# y = tanh(w*x + bias), loss = y**2
x = torch.tensor(0.5)
w = torch.tensor(2.0, requires_grad=True)
bias = torch.tensor(-0.5, requires_grad=True)
z = w * x + bias
y = torch.tanh(z)
loss = y ** 2
print(f"z={z.item():.4f} y={y.item():.4f} loss={loss.item():.4f}")
""")
n.code("""
loss.backward()
print(f"w.grad    {w.grad.item():.4f}")
print(f"bias.grad {bias.grad.item():.4f}")
""")
n.code("""
# chain rule by hand: dloss/dy * dy/dz * dz/dparam
yv = math.tanh(0.5)
dloss_dz = 2 * yv * (1 - yv ** 2)     # tanh'(z) = 1 - tanh(z)^2
print(f"hand w    {dloss_dz * 0.5:.4f}")
print(f"hand bias {dloss_dz * 1.0:.4f}")
""")

# ---- 2.3 accumulation ----------------------------------------------------------------
n.md("## 2.3 Why gradients accumulate, and zero_grad")
n.code("""
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2                            # dy/dx = 2x = 6
y.backward(retain_graph=True)
print(x.grad)
y.backward()
print(x.grad)                         # added to the old value: 12
""")
n.code("""
x.grad.zero_()                        # reset in place
print(x.grad)
x.grad = None                         # or drop it; both work
print(x.grad)
""")
n.code("""
w = torch.tensor(1.0, requires_grad=True)
for step in range(3):                 # forgot to zero: grads pile up
    (w * 2).backward()
    print("no zero  step", step, w.grad.item())
""")
n.code("""
w = torch.tensor(1.0, requires_grad=True)
for step in range(3):
    w.grad = None                     # zero first, then backward
    (w * 2).backward()
    print("zeroed   step", step, w.grad.item())
""")

# ---- 2.4 no_grad, detach, leaf --------------------------------------------------------
n.md("## 2.4 no_grad, detach, leaf tensors")
n.code("""
p = torch.tensor([1.0, 2.0], requires_grad=True)
q = p * 3
print("p leaf?", p.is_leaf, "| q leaf?", q.is_leaf)
print("q.requires_grad", q.requires_grad, "| q.grad_fn", type(q.grad_fn).__name__)
""")
n.code("""
with torch.no_grad():
    r = p * 3
print(r.requires_grad, r.grad_fn)
print((p * 3).requires_grad)          # outside the block it tracks again
""")
n.code("""
d = q.detach()
print(d.requires_grad)
d[0] = 100.0                          # shares data with q
print(q)
""")
n.code("""
w = torch.tensor([2.0], requires_grad=True)
(w ** 2).sum().backward()             # grad = 2w = 4
lr = 0.1
try:
    w -= lr * w.grad                  # in-place on a leaf that needs grad
except RuntimeError as err:
    print("RuntimeError:", str(err)[:80])
""")
n.code("""
with torch.no_grad():
    w -= lr * w.grad                  # 2.0 - 0.1 * 4.0
print(w)
print(w.requires_grad)
""")

# ---- 2.5 gradcheck -------------------------------------------------------------------
n.md("## 2.5 Check gradients numerically")
n.code("""
from torch.autograd import gradcheck

def f1(x):
    return (x * torch.sin(x)).sum()

x1 = torch.tensor([0.3, -1.2, 2.0], dtype=torch.float64, requires_grad=True)
print(gradcheck(f1, (x1,)))
""")
n.code("""
torch.manual_seed(0)
W = torch.randn(3, 2, dtype=torch.float64)

def f2(x):
    return torch.tanh(x @ W) ** 2     # vector output

x2 = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
print(gradcheck(f2, (x2,)))
""")
n.code("""
# manual finite difference: (f(x+h) - f(x-h)) / 2h
t = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
g = t * torch.sin(t)
g.backward()
h = 1e-6
fd = ((1.3 + h) * math.sin(1.3 + h) - (1.3 - h) * math.sin(1.3 - h)) / (2 * h)
print(f"autograd {t.grad.item():.8f}")
print(f"numeric  {fd:.8f}")
print(f"|diff|   {abs(t.grad.item() - fd):.2e}")
""")

n.save(Path(__file__).resolve().parents[1] / "ch02" / "ch02.ipynb")
print("ok", len(n.cells), "cells")
