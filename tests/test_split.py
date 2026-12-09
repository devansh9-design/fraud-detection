import json
import re
from pathlib import Path

import pandas as pd
import pytest

from fraud.data import compute_bounds, load_splits, time_split

ROOT = Path(__file__).resolve().parents[1]


def test_time_split_is_ordered_and_disjoint(raw_df):
    train, valid, test = time_split(raw_df)
    assert len(train) + len(valid) + len(test) == len(raw_df)
    assert train.Time.max() < valid.Time.min()
    assert valid.Time.max() < test.Time.min()
    assert not set(train.index) & set(valid.index)
    assert not set(valid.index) & set(test.index)


def test_split_fractions_roughly_60_20_20(raw_df):
    train, valid, test = time_split(raw_df)
    n = len(raw_df)
    assert abs(len(train) / n - 0.6) < 0.02
    assert abs(len(valid) / n - 0.2) < 0.02


def test_identical_timestamps_never_straddle_a_boundary():
    df = pd.DataFrame({"Time": [0, 1, 1, 1, 2, 2, 3, 3, 3, 4], "Class": 0})
    b = compute_bounds(df, 0.3, 0.3)
    train, valid, test = time_split(df, b)
    for t in df.Time.unique():
        assert sum(t in part.Time.values for part in (train, valid, test)) == 1


def test_load_splits_returns_only_train_and_valid(raw_df):
    out = load_splits(raw_df)
    assert len(out) == 2
    _, _, test = time_split(raw_df)
    assert not set(out[0].index) & set(test.index)
    assert not set(out[1].index) & set(test.index)


def test_only_final_evaluation_touches_the_test_set():
    allowed = {"final_evaluation.py", "make_demo_sample.py"}
    for f in list((ROOT / "scripts").glob("*.py")) + list((ROOT / "src").rglob("*.py")):
        if f.name in allowed or f.name == "data.py":
            continue
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"load_test_set|time_split\(", text), f"{f} reaches the test set"


def test_final_evaluation_refuses_second_run(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import final_evaluation as fe

    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"status": "completed"}) + "\n")
    monkeypatch.setattr(fe, "LOG", log)
    monkeypatch.setattr(sys, "argv", ["final_evaluation.py"])
    with pytest.raises(SystemExit):
        fe.main()
    events = [json.loads(x) for x in log.read_text().splitlines()]
    assert events[-1]["status"] == "refused"  # the refused attempt is logged too
