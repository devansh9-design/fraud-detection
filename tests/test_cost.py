import numpy as np
import pytest

from fraud.cost import (
    best_threshold,
    confusion_costs,
    cost_curve,
    expected_cost_decision,
    no_model_cost,
)

Y = np.array([1, 1, 0, 0, 0, 1])
P = np.array([0.9, 0.4, 0.8, 0.2, 0.1, 0.05])
AMT = np.array([100.0, 50.0, 10.0, 10.0, 10.0, 2.0])


def test_confusion_costs_by_hand():
    c = confusion_costs(Y, P, AMT, threshold=0.5, review_cost=5)
    # flagged: 0.9 (fraud, caught) and 0.8 (normal, false alarm)
    assert (c["tp"], c["fp"], c["fn"], c["flagged"]) == (1, 1, 2, 2)
    assert c["missed_fraud_amount"] == 52.0  # 50 + 2
    assert c["false_alarm_cost"] == 5.0
    assert c["total_cost"] == 57.0


def test_no_model_cost_is_all_fraud_money():
    assert no_model_cost(Y, AMT) == 152.0
    assert confusion_costs(Y, P, AMT, 1.01, 5)["total_cost"] == 152.0


def test_cost_curve_matches_loop():
    ts = np.linspace(0, 1, 37)
    _, c = cost_curve(Y, P, AMT, 5, ts)
    expected = [confusion_costs(Y, P, AMT, t, 5)["total_cost"] for t in ts]
    assert np.allclose(c, expected)


def test_best_threshold_on_toy_data():
    # t=0.4 flags 0.9, 0.8, 0.4 -> misses 2, one false alarm: 2 + 5 = 7 (the minimum)
    t, c = best_threshold(Y, P, AMT, 5)
    assert c == pytest.approx(7.0)
    assert 0.2 < t <= 0.4


def test_expensive_reviews_push_threshold_up():
    t_cheap, _ = best_threshold(Y, P, AMT, 1)
    t_dear, _ = best_threshold(Y, P, AMT, 1000)
    assert t_dear >= t_cheap


def test_expected_cost_rule():
    assert expected_cost_decision([0.1, 0.1], [100, 10], 5).tolist() == [True, False]
