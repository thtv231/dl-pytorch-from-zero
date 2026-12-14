"""Device choice and seeding, device-agnostic (CUDA / Apple MPS / CPU)."""
from __future__ import annotations

import os
import random

import numpy as np
import torch

MIN_GPU_GB = 4.0  # small laptop GPUs crash under load (BSOD on a 2 GB card): use CPU


def pick_device(prefer: str | None = None) -> torch.device:
    """Return the best device. TW_DEVICE or `prefer` overrides ("cpu", "cuda", "mps")."""
    want = prefer or os.environ.get("TW_DEVICE")
    if want:
        return torch.device(want)
    acc = getattr(torch, "accelerator", None)
    if acc is not None and acc.is_available():
        dev = acc.current_accelerator()
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    else:
        return torch.device("cpu")
    if dev.type == "cuda":
        gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        if gb < MIN_GPU_GB:
            return torch.device("cpu")
    return torch.device(dev.type)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA / MPS device


def amp_dtype(device: torch.device) -> torch.dtype | None:
    """bf16 where the GPU supports it, fp16 otherwise (T4), None on CPU."""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return None
