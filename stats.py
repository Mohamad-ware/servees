"""Small statistics for the experiments, written by us (no scipy): mean and 95% interval.

The interval uses Student's t, because each cell has only tens of games:
    mean +- t(0.975, n - 1) * s / sqrt(n)
where s is the sample standard deviation. The t values come from a standard table.
"""
from __future__ import annotations

import math

# t(0.975, df) from a standard table. For a df not listed we use the next SMALLER df,
# whose t is larger: the interval is then slightly wider, never too narrow.
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 25: 2.060, 29: 2.045, 30: 2.042,
         40: 2.021, 60: 2.000, 99: 1.984, 120: 1.980}


def t_975(df: int) -> float:
    """Two-sided 95% critical value of Student's t with `df` degrees of freedom."""
    if df < 1:
        raise ValueError("need at least 2 values for an interval")
    usable = [k for k in T_975 if k <= df]
    return T_975[max(usable)] if df <= 120 else 1.960


def mean_ci(values: list[float]) -> tuple[float, float]:
    """(mean, half-width of the 95% confidence interval)."""
    n = len(values)
    mean = sum(values) / n
    s = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return mean, t_975(n - 1) * s / math.sqrt(n)