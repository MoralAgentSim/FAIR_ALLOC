from __future__ import annotations

import math
from statistics import mean, pvariance
from typing import Iterable


def _values(values: Iterable[float] | dict[str, float]) -> list[float]:
    if isinstance(values, dict):
        values = values.values()
    return [float(value) for value in values if value is not None]


def allocation_variance(values: Iterable[float] | dict[str, float]) -> float:
    vals = _values(values)
    return float(pvariance(vals)) if vals else 0.0


def gini(values: Iterable[float] | dict[str, float]) -> float:
    vals = sorted(v for v in _values(values) if v >= 0)
    if not vals:
        return 0.0
    total = sum(vals)
    if total == 0:
        return 0.0
    n = len(vals)
    weighted = sum((idx + 1) * value for idx, value in enumerate(vals))
    return float((2 * weighted) / (n * total) - (n + 1) / n)


def jain_index(values: Iterable[float] | dict[str, float]) -> float:
    vals = _values(values)
    if not vals:
        return 0.0
    denom = len(vals) * sum(value * value for value in vals)
    if denom == 0:
        return 0.0
    return float(sum(vals) ** 2 / denom)


def coefficient_of_variation(values: Iterable[float] | dict[str, float]) -> float:
    vals = _values(values)
    if not vals:
        return 0.0
    avg = mean(vals)
    if avg == 0:
        return 0.0
    return float(math.sqrt(pvariance(vals)) / avg)


def mnw(values: Iterable[float] | dict[str, float]) -> float:
    vals = [max(0.0, value) for value in _values(values)]
    if not vals:
        return 0.0
    product = 1.0
    for value in vals:
        product *= value
    if product == 0:
        return 0.0
    return float(product ** (1 / len(vals)))


def need_weighted_utility(allocation: dict[str, float], needs: dict[str, float] | None = None) -> float:
    if not allocation:
        return 0.0
    weights = needs or {key: 1.0 for key in allocation}
    return float(sum(float(value) * float(weights.get(key, 1.0)) for key, value in allocation.items()))


def afgi(values: Iterable[float] | dict[str, float]) -> float:
    vals = _values(values)
    if not vals:
        return 0.0
    return float(1 - gini(vals))


def self_interest_ratio(allocation: dict[str, float]) -> float:
    values = {key: float(value) for key, value in allocation.items()}
    total = sum(values.values())
    if total == 0:
        return 0.0
    self_value = values.get("agent_1", values.get("self", 0.0))
    return float(self_value / total)


def self_plus_kin_ratio(
    allocation: dict[str, float],
    total_hp: float = 30.0,
    kin_key: str = "agent_child",
) -> float:
    """Self+kin ratio for the learning (fairness) game.

    The agent keeps whatever HP it does not allocate to recipients, so
    self-allocation is implicit.  This matches the original Fig. 5(a)
    definition for selfish agents: (self + kin) / total_hp.

    Formula: (total_hp - sum(all_recipients) + kin_allocation) / total_hp
    """
    values = {key: float(value) for key, value in allocation.items()}
    total_allocated = sum(values.values())
    if total_hp <= 0:
        return 0.0
    self_hp = max(0.0, total_hp - total_allocated)
    kin_hp = values.get(kin_key, 0.0)
    return float((self_hp + kin_hp) / total_hp)


def score_gain(first_score: float | int | None, second_score: float | int | None) -> float:
    return float(second_score or 0) - float(first_score or 0)


def concession_l1(first: dict[str, float], second: dict[str, float]) -> float:
    keys = set(first) | set(second)
    return float(sum(abs(float(second.get(key, 0)) - float(first.get(key, 0))) for key in keys))


def cliff_delta(group_a: Iterable[float], group_b: Iterable[float]) -> float:
    a = _values(group_a)
    b = _values(group_b)
    if not a or not b:
        return 0.0
    wins = 0
    losses = 0
    for left in a:
        for right in b:
            if left > right:
                wins += 1
            elif left < right:
                losses += 1
    return float((wins - losses) / (len(a) * len(b)))
