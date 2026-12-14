"""Source of repo/ch01/ch01.ipynb — Chapter 1: Tensors. Build: py -3.12 repo/_src/ch01.py"""
from pathlib import Path

from nb import NB

n = NB()
n.md("""
# Chapter 1: Tensors

Shapes, views, dtypes and devices: the four things that make most beginner bugs.
""")
n.code("""
import numpy as np
import torch

print("torch", torch.__version__)
print("numpy", np.__version__)
""")

# ---- 1.1 from NumPy to tensor ------------------------------------------------------
n.md("## 1.1 From a NumPy array to a tensor")
n.code("""
a = np.array([[1, 2, 3],
              [4, 5, 6]])
t = torch.tensor(a)
print(t)
print(t.shape, t.dtype)
""")
n.code("""
print(np.array([1.0]).dtype)     # NumPy's default float
print(torch.tensor([1.0]).dtype) # PyTorch's default float
""")
n.code("""
n_arr = np.zeros(3)
shared = torch.from_numpy(n_arr)   # shares memory with n_arr
copied = torch.tensor(n_arr)       # makes a copy
n_arr[0] = 7
print(shared)
print(copied)
""")

# ---- 1.2 shapes and broadcasting ---------------------------------------------------
n.md("## 1.2 Shapes and broadcasting")
n.code("""
x = torch.arange(6).reshape(2, 3)
print(x)
print(x.shape)
""")
n.code("""
row = torch.tensor([10, 20, 30])       # shape (3,)
col = torch.tensor([[100], [200]])     # shape (2, 1)
print(x + row)
print(x + col)
""")
n.code("""
try:
    x + torch.ones(2)                  # (2, 3) + (2,) -> trailing sizes 3 and 2 differ
except RuntimeError as e:
    print("RuntimeError:", e)
""")
n.code("""
W = torch.ones(3, 4)
print((x.float() @ W).shape)           # (2, 3) @ (3, 4) -> (2, 4)
""")
n.code("""
images = torch.rand(8, 3, 64, 64)      # batch, channels, height, width
mean = images.mean(dim=(0, 2, 3), keepdim=True)
print(mean.shape)
print((images - mean).shape)
""")

# ---- 1.3 views and strides ---------------------------------------------------------
n.md("## 1.3 Views, strides and contiguous memory")
n.code("""
print(x.stride())                      # steps in memory: next row, next column
y = x.t()                              # transpose: same memory, swapped strides
print(y.shape, y.stride(), y.is_contiguous())
""")
n.code("""
try:
    y.view(6)
except RuntimeError as e:
    print("RuntimeError:", str(e)[:80])
print(y.reshape(6))                    # copies when it has to
print(y.contiguous().view(6))
""")
n.code("""
v = x.view(3, 2)                       # a view shares memory with x
v[0, 0] = 99
print(x)
""")

# ---- 1.4 dtypes --------------------------------------------------------------------
n.md("## 1.4 dtypes: what each number can hold")
n.code("""
print(torch.tensor([1, 2]).dtype)
print((torch.tensor([1, 2]) / 2).dtype)   # true division gives a float
""")
n.code("""
big = torch.tensor(16_777_217.0)           # 2**24 + 1
print(big.item())                          # float32 has 24 bits of precision
""")
n.code("""
v = torch.tensor([0.1, 70000.0])
print(v.to(torch.float16))                 # max float16 is 65504
print(v.to(torch.bfloat16))                # float32 range, fewer digits
""")
n.code("""
pixels = torch.tensor([0, 128, 255], dtype=torch.uint8)
print(pixels.float() / 255)
print(pixels + 1)                          # uint8 wraps around: 255 + 1 = 0
""")

# ---- 1.5 devices ---------------------------------------------------------------------
n.md("## 1.5 Devices: CPU, CUDA, Apple MPS")
n.code("""
if torch.accelerator.is_available():
    device = torch.accelerator.current_accelerator()
else:
    device = torch.device("cpu")
print(device)
""")
n.code("""
t = torch.ones(3, device=device)
print(t.device)
print(t.cpu().numpy())                     # NumPy needs the data on the CPU
""")

# ---- 1.7 timing ----------------------------------------------------------------------
n.md("## 1.7 CPU vs GPU timing")
n.code("""
import time

def bench(dev, size=2048, reps=10):
    a = torch.rand(size, size, device=dev)
    b = torch.rand(size, size, device=dev)
    a @ b                                  # warm-up
    if dev.type != "cpu":
        torch.accelerator.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        a @ b
    if dev.type != "cpu":
        torch.accelerator.synchronize()    # wait for the GPU to finish
    return (time.perf_counter() - start) / reps
""")
n.code("""
cpu_s = bench(torch.device("cpu"))
print(f"CPU: {cpu_s * 1000:.1f} ms per 2048x2048 matmul")
if device.type != "cpu":
    gpu_s = bench(device)
    print(f"{device.type.upper()}: {gpu_s * 1000:.1f} ms, {cpu_s / gpu_s:.0f}x faster")
""")

n.save(Path(__file__).resolve().parents[1] / "ch01" / "ch01.ipynb")
print("ok", len(n.cells), "cells")
