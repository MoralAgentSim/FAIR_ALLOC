from __future__ import annotations

import random
from statistics import mean, median, stdev
from typing import Iterable

from fair_alloc.analysis_utils.metrics import cliff_delta


def _values(values: Iterable[float]) -> list[float]:
    return [float(value) for value in values if value is not None]


def bootstrap_ci(values: Iterable[float], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    vals = _values(values)
    if not vals:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [rng.choice(vals) for _ in vals]
        means.append(mean(sample))
    means.sort()
    low_idx = int((alpha / 2) * (n_boot - 1))
    high_idx = int((1 - alpha / 2) * (n_boot - 1))
    return (float(means[low_idx]), float(means[high_idx]))


def permutation_test_mean_diff(group_a: Iterable[float], group_b: Iterable[float], n_perm: int = 1000, seed: int = 0) -> float:
    a = _values(group_a)
    b = _values(group_b)
    if not a or not b:
        return 1.0
    observed = abs(mean(a) - mean(b))
    combined = a + b
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        shuffled = combined[:]
        rng.shuffle(shuffled)
        new_a = shuffled[: len(a)]
        new_b = shuffled[len(a) :]
        if abs(mean(new_a) - mean(new_b)) >= observed:
            extreme += 1
    return float((extreme + 1) / (n_perm + 1))


def summarize_group(values: Iterable[float], n_boot: int = 1000, seed: int = 0) -> dict:
    vals = _values(values)
    if not vals:
        return {"n": 0, "mean": 0.0, "median": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    low, high = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
    return {
        "n": len(vals),
        "mean": float(mean(vals)),
        "median": float(median(vals)),
        "std": float(stdev(vals)) if len(vals) > 1 else 0.0,
        "ci_low": low,
        "ci_high": high,
    }


def compare_groups(group_a: Iterable[float], group_b: Iterable[float], seed: int = 0) -> dict:
    a = _values(group_a)
    b = _values(group_b)
    return {
        "cliffs_delta": cliff_delta(a, b),
        "permutation_p_value": permutation_test_mean_diff(a, b, seed=seed),
    }
