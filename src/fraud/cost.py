"""Cost model and threshold choice.

A transaction is flagged when its fraud probability p >= threshold.
- Missed fraud (false negative): costs the transaction Amount.
- False alarm (false positive): costs a fixed analyst review cost (default EUR 5).
- Caught fraud and correctly passed transactions cost nothing in this model.
"""

from __future__ import annotations

import numpy as np


def confusion_costs(y, p, amount, threshold: float, review_cost: float) -> dict:
    y, p, amount = np.asarray(y), np.asarray(p), np.asarray(amount, dtype=float)
    flag = p >= threshold
    fn = (y == 1) & ~flag
    fp = (y == 0) & flag
    tp = (y == 1) & flag
    missed = float(amount[fn].sum())
    review = float(fp.sum() * review_cost)
    return {
        "threshold": float(threshold),
        "flagged": int(flag.sum()),
        "tp": int(tp.sum()),
        "fp": int(fp.sum()),
        "fn": int(fn.sum()),
        "missed_fraud_amount": missed,
        "false_alarm_cost": review,
        "total_cost": missed + review,
    }


def total_cost(y, p, amount, threshold: float, review_cost: float) -> float:
    return confusion_costs(y, p, amount, threshold, review_cost)["total_cost"]


def cost_curve(y, p, amount, review_cost: float, thresholds=None):
    """Vectorised total cost at each threshold. Returns (thresholds, costs)."""
    y, p, amount = np.asarray(y), np.asarray(p, dtype=float), np.asarray(amount, dtype=float)
    if thresholds is None:
        thresholds = candidate_thresholds(p)
    thresholds = np.asarray(thresholds, dtype=float)
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    fraud_amt = np.where(y[order] == 1, amount[order], 0.0)
    is_neg = (y[order] == 0).astype(float)
    cum_fraud_amt = np.concatenate([[0.0], np.cumsum(fraud_amt)])
    cum_neg = np.concatenate([[0.0], np.cumsum(is_neg)])
    # rows with p < t are not flagged: index of first p >= t
    cut = np.searchsorted(ps, thresholds, side="left")
    missed = cum_fraud_amt[cut]
    fp = cum_neg[-1] - cum_neg[cut]
    return thresholds, missed + review_cost * fp


def candidate_thresholds(p, max_points: int = 2000) -> np.ndarray:
    u = np.unique(np.asarray(p, dtype=float))
    if len(u) > max_points:
        u = np.unique(np.quantile(u, np.linspace(0, 1, max_points)))
    return np.concatenate([u, [1.0 + 1e-9]])  # last point = flag nothing


def best_threshold(y, p, amount, review_cost: float, thresholds=None) -> tuple[float, float]:
    """Threshold with the lowest total cost. Cost is flat between neighbouring scores, so
    when several candidates tie we take the middle of the tied range rather than its edge."""
    t, c = cost_curve(y, p, amount, review_cost, thresholds)
    tied = t[np.isclose(c, c.min(), rtol=0, atol=1e-9)]
    t_best = float(tied[len(tied) // 2])  # an actual tied candidate, so its cost is the minimum
    return t_best, float(c.min())


def no_model_cost(y, amount) -> float:
    """Cost when nothing is flagged: every fraud is lost."""
    y, amount = np.asarray(y), np.asarray(amount, dtype=float)
    return float(amount[y == 1].sum())


def expected_cost_decision(p, amount, review_cost: float) -> np.ndarray:
    """Bayes-optimal per-transaction rule with calibrated p: flag when p * Amount > review cost."""
    return np.asarray(p) * np.asarray(amount, dtype=float) > review_cost
