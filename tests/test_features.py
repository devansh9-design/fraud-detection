import numpy as np
import pandas as pd
import pytest

from fraud.features import (
    MODEL_FEATURES,
    build_features,
    hour_of_day,
    log_amount,
    time_index,
)


def test_hour_of_day_wraps_after_24h():
    assert hour_of_day([0, 3599, 3600, 23 * 3600, 25 * 3600 + 5]).tolist() == [0, 0, 1, 23, 1]


def test_log_amount():
    assert log_amount([0.0])[0] == 0.0
    assert np.isclose(log_amount([np.e - 1])[0], 1.0)
    with pytest.raises(ValueError):
        log_amount([-1.0])


def test_time_index_orders_by_time():
    df = pd.DataFrame({"Time": [50.0, 10.0, 30.0]})
    assert time_index(df).tolist() == [2, 0, 1]


def test_build_features_columns_and_cyclic_hour(raw_df):
    X = build_features(raw_df)
    assert list(X.columns) == MODEL_FEATURES
    assert "Time" not in X.columns and "Amount" not in X.columns  # no raw time leakage
    assert np.allclose(X.hour_sin**2 + X.hour_cos**2, 1)
    assert len(X) == len(raw_df)


def test_build_features_requires_all_inputs(raw_df):
    with pytest.raises(KeyError):
        build_features(raw_df.drop(columns=["V7"]))
