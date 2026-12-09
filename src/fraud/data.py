"""Loading and the chronological train / validation / test split.

The test set is deliberately hard to reach: `load_splits()` returns only train and
validation. The test rows are available only through `load_test_set()`, which is
called from `scripts/final_evaluation.py` and nowhere else.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .config import RAW_CSV, TARGET, TRAIN_FRAC, VALID_FRAC


@dataclass(frozen=True)
class SplitBounds:
    """Half-open time intervals: train [min, t1), valid [t1, t2), test [t2, max]."""

    t_train_end: float
    t_valid_end: float

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `make data` first")
    df = pd.read_csv(path)
    return df.sort_values("Time", kind="mergesort").reset_index(drop=True)


def compute_bounds(df: pd.DataFrame, train_frac: float = TRAIN_FRAC,
                   valid_frac: float = VALID_FRAC) -> SplitBounds:
    """Cut points are Time values, so rows sharing a timestamp never straddle a boundary."""
    times = df["Time"].sort_values(kind="mergesort").to_numpy()
    n = len(times)
    t1 = float(times[int(n * train_frac)])
    t2 = float(times[int(n * (train_frac + valid_frac))])
    if not t1 < t2:
        raise ValueError("degenerate split: validation window is empty")
    return SplitBounds(t1, t2)


def time_split(df: pd.DataFrame, bounds: SplitBounds | None = None):
    """Return (train, valid, test) ordered by time with no overlap."""
    bounds = bounds or compute_bounds(df)
    t = df["Time"]
    train = df[t < bounds.t_train_end]
    valid = df[(t >= bounds.t_train_end) & (t < bounds.t_valid_end)]
    test = df[t >= bounds.t_valid_end]
    return train.copy(), valid.copy(), test.copy()


def load_splits(df: pd.DataFrame | None = None):
    """Train and validation only. Use this everywhere except final evaluation."""
    df = load_raw() if df is None else df
    train, valid, _ = time_split(df)
    return train, valid


def load_test_set(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """The held-out test window. Only scripts/final_evaluation.py may call this."""
    df = load_raw() if df is None else df
    return time_split(df)[2]


def xy(df: pd.DataFrame):
    return df.drop(columns=[TARGET]), df[TARGET].to_numpy()
