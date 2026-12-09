import numpy as np

from fraud.metrics import all_metrics, bootstrap_ci, precision_at_k, recall_at_precision


def test_recall_at_precision_perfect_and_partial():
    y = np.array([1, 1, 0, 0])
    assert recall_at_precision(y, np.array([0.9, 0.8, 0.2, 0.1]), 0.9) == 1.0
    # ranking: 1, 0, 1, 0 -> precision >= 0.9 only after the first item: recall 0.5
    assert recall_at_precision(y, np.array([0.9, 0.3, 0.8, 0.1]), 0.9) == 0.5


def test_precision_at_k():
    y = np.array([1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.1, 0.0])
    assert precision_at_k(y, p, 1) == 1.0
    assert precision_at_k(y, p, 2) == 0.5
    assert precision_at_k(y, p, 100) == 0.4


def test_never_fraud_baseline_pr_auc_equals_prevalence():
    y = np.array([1] + [0] * 99)
    m = all_metrics(y, np.zeros(100), k=10)
    assert np.isclose(m["pr_auc"], 0.01)
    assert m["roc_auc"] == 0.5


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=2000) < 0.05).astype(int)
    p = np.clip(y * 0.5 + rng.uniform(size=2000) * 0.6, 0, 1)
    from sklearn.metrics import average_precision_score

    ci = bootstrap_ci(y, p, {"ap": average_precision_score}, n_boot=200, seed=1)["ap"]
    assert ci["ci_low"] <= ci["value"] <= ci["ci_high"]
    assert ci["n_boot"] == 200
