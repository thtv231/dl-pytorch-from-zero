"""Small statistics helpers: mean with a t-interval over seeds, paired difference."""
from __future__ import annotations

import math
from statistics import mean, stdev

# two-sided 95% t critical values for df = 1..30
_T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t95(df: int) -> float:
    if df < 1:
        raise ValueError("need at least 2 values")
    return _T95[df - 1] if df <= 30 else 1.96


def mean_ci(values: list[float]) -> dict:
    """Mean and 95% confidence half-width (t-distribution, n-1 df)."""
    n = len(values)
    m = mean(values)
    if n < 2:
        return {"n": n, "mean": m, "half": float("nan"), "lo": float("nan"), "hi": float("nan")}
    h = t95(n - 1) * stdev(values) / math.sqrt(n)
    return {"n": n, "mean": m, "half": h, "lo": m - h, "hi": m + h}


def paired_diff_ci(a: list[float], b: list[float]) -> dict:
    """CI of mean(b - a) when a[i], b[i] share seed i. A gain is 'real' if lo > 0."""
    if len(a) != len(b):
        raise ValueError("paired lists must have the same length")
    return mean_ci([y - x for x, y in zip(a, b)])
