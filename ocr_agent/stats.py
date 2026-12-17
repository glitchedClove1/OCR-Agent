"""How sure is a difference between two runs? Paired bootstrap over receipts (plan I3).

With 100 receipts, one receipt = 1 point of accuracy, and the model doesn't even answer identically twice
(plan H1: 7 of 100 answers changed between two identical runs). So "+2 points" may be luck. The bootstrap
re-draws the 100 receipts at random (with repeats) thousands of times, recomputes both runs' scores on the
SAME draw each time, and reports the middle 95 % of the differences. If that range contains 0, the
difference is not shown to be real.
"""
from __future__ import annotations

import random
from typing import Callable, Sequence


def paired_bootstrap(ids: Sequence, metric_a: Callable[[list], float], metric_b: Callable[[list], float],
                     n: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """Return (observed difference b - a, low, high) of the `level` interval. `metric_x(ids)` scores a run on
    the given list of receipt ids (repeats allowed)."""
    ids = list(ids)
    rng = random.Random(seed)
    observed = metric_b(ids) - metric_a(ids)
    diffs = []
    for _ in range(n):
        draw = [ids[rng.randrange(len(ids))] for _ in ids]
        diffs.append(metric_b(draw) - metric_a(draw))
    diffs.sort()
    lo = diffs[int((1 - level) / 2 * n)]
    hi = diffs[min(n - 1, int((1 + level) / 2 * n))]
    return observed, lo, hi


def field_accuracy(rows_by_id: dict, field: str) -> Callable[[list], float]:
    """Accuracy of one field over a list of receipt ids (rows from fields.score_fields)."""
    def metric(ids: list) -> float:
        if field == "total_strict":
            return sum(rows_by_id[i]["total_strict"] for i in ids) / len(ids)
        return sum(rows_by_id[i]["correct"][field] for i in ids) / len(ids)
    return metric


def item_f1(rows_by_id: dict) -> Callable[[list], float]:
    """Pooled item F1 over a list of receipt ids (same formula as fields.summarise_fields)."""
    def metric(ids: list) -> float:
        tp = sum(rows_by_id[i]["items_tp"] for i in ids)
        npred = sum(rows_by_id[i]["items_pred"] for i in ids)
        ngt = sum(rows_by_id[i]["items_gt"] for i in ids)
        p = tp / npred if npred else 0.0
        r = tp / ngt if ngt else 0.0
        return 2 * p * r / (p + r) if p + r else 0.0
    return metric
