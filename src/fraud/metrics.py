"""Evaluation metrics for rare-event scoring, plus bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)


def recall_at_precision(y, p, min_precision: float) -> float:
    """Highest recall achievable at any threshold whose precision >= min_precision."""
    y = np.asarray(y)
    if y.sum() == 0:
        return float("nan")
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def precision_at_k(y, p, k: int) -> float:
    """Precision among the k highest-scored rows (the analysts' review queue)."""
    y, p = np.asarray(y), np.asarray(p)
    k = min(int(k), len(y))
    if k <= 0:
        return float("nan")
    top = np.argsort(-p, kind="mergesort")[:k]
    return float(y[top].mean())


def safe(fn: Callable, y, p) -> float:
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(fn(y, p))


def all_metrics(y, p, k: int = 100) -> dict[str, float]:
    return {
        "pr_auc": safe(average_precision_score, y, p),
        "roc_auc": safe(roc_auc_score, y, p),
        "recall_at_p90": recall_at_precision(y, p, 0.90),
        "recall_at_p95": recall_at_precision(y, p, 0.95),
        "precision_at_k": precision_at_k(y, p, k),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
    }


def bootstrap_ci(y, p, metric_fns: dict[str, Callable], n_boot: int = 1000,
                 seed: int = 42, alpha: float = 0.05, extra: dict | None = None) -> dict:
    """Percentile bootstrap over rows. `extra` holds aligned arrays (e.g. amount) that
    are resampled with y/p and passed to metric functions as keyword arguments."""
    y, p = np.asarray(y), np.asarray(p)
    extra = {k: np.asarray(v) for k, v in (extra or {}).items()}
    rng = np.random.default_rng(seed)
    n = len(y)
    samples = {name: [] for name in metric_fns}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() == 0:
            continue
        kw = {k: v[idx] for k, v in extra.items()}
        for name, fn in metric_fns.items():
            samples[name].append(fn(y[idx], p[idx], **kw))
    out = {}
    for name, fn in metric_fns.items():
        s = np.asarray(samples[name], dtype=float)
        kw = extra
        out[name] = {
            "value": float(fn(y, p, **kw)),
            "ci_low": float(np.nanpercentile(s, 100 * alpha / 2)),
            "ci_high": float(np.nanpercentile(s, 100 * (1 - alpha / 2))),
            "n_boot": int(len(s)),
        }
    return out
