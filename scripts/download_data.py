"""Download and verify the ULB "Credit Card Fraud Detection" dataset.

Source order:
  1. OpenML (dataset id 1597, "creditcard") - no login needed.
  2. Kaggle API (mlg-ulb/creditcardfraud) - needs ~/.kaggle/kaggle.json.

Verification: row count, fraud count, total Amount, and a SHA-256 of a canonical
CSV serialisation (independent of the source's formatting), pinned in
data/checksums.json. Output: data/raw/creditcard.csv (gitignored).

Licence: Open Database License (ODbL) 1.0, per the Kaggle dataset page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud.config import (  # noqa: E402
    EXPECTED_FRAUD,
    EXPECTED_ROWS,
    RAW_CSV,
    RAW_FEATURES,
    TARGET,
)

CHECKSUM_FILE = ROOT / "data" / "checksums.json"
COLUMNS = [*RAW_FEATURES, TARGET]


def canonical_sha256(df: pd.DataFrame) -> str:
    """Hash a source-independent serialisation: fixed column order, rows sorted, 6 d.p."""
    canon = df[COLUMNS].copy()
    canon[TARGET] = canon[TARGET].astype(int)
    canon = canon.sort_values(COLUMNS, kind="mergesort").reset_index(drop=True)
    payload = canon.to_csv(index=False, float_format="%.6f", lineterminator="\n")
    return hashlib.sha256(payload.encode()).hexdigest()


def from_openml() -> pd.DataFrame:
    import openml

    ds = openml.datasets.get_dataset(1597, download_data=True, download_qualities=False,
                                     download_features_meta_data=False)
    # OpenML marks `Time` as the row-id attribute, so it must be requested explicitly.
    X, y, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe",
                             include_row_id=True, include_ignore_attribute=True)
    df = X.copy()
    df[TARGET] = pd.Series(y).astype(str).str.strip("'\"").astype(int).to_numpy()
    return df


def from_kaggle(tmp: Path) -> pd.DataFrame:
    cred = Path.home() / ".kaggle" / "kaggle.json"
    if not cred.exists():
        raise RuntimeError(
            "Kaggle fallback needs ~/.kaggle/kaggle.json. Create an API token at "
            "https://www.kaggle.com/settings -> 'Create New Token' and save it there."
        )
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files("mlg-ulb/creditcardfraud", path=str(tmp), quiet=False)
    with zipfile.ZipFile(tmp / "creditcardfraud.zip") as z:
        z.extractall(tmp)
    return pd.read_csv(tmp / "creditcard.csv")


def verify(df: pd.DataFrame) -> dict:
    missing = set(COLUMNS) - set(df.columns)
    assert not missing, f"missing columns: {missing}"
    n, n_fraud = len(df), int(df[TARGET].sum())
    assert n == EXPECTED_ROWS, f"expected {EXPECTED_ROWS} rows, got {n}"
    assert n_fraud == EXPECTED_FRAUD, f"expected {EXPECTED_FRAUD} frauds, got {n_fraud}"
    assert set(df[TARGET].unique()) == {0, 1}
    info = {
        "rows": n,
        "fraud": n_fraud,
        "amount_total": round(float(df["Amount"].sum()), 2),
        "sha256_canonical": canonical_sha256(df),
    }
    if CHECKSUM_FILE.exists():
        pinned = json.loads(CHECKSUM_FILE.read_text())
        assert info["sha256_canonical"] == pinned["sha256_canonical"], (
            "checksum mismatch: data differs from the pinned copy"
        )
        assert abs(info["amount_total"] - pinned["amount_total"]) < 0.01
        info["checksum_status"] = "matches pinned"
    else:
        CHECKSUM_FILE.parent.mkdir(parents=True, exist_ok=True)
        CHECKSUM_FILE.write_text(json.dumps(info, indent=2) + "\n")
        info["checksum_status"] = "pinned (first download)"
    return info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["auto", "openml", "kaggle"], default="auto")
    p.add_argument("--force", action="store_true", help="re-download even if present")
    args = p.parse_args()

    if RAW_CSV.exists() and not args.force:
        df = pd.read_csv(RAW_CSV)
        print("Already downloaded; verifying:", verify(df))
        return

    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = None
    if args.source in ("auto", "openml"):
        try:
            print("Fetching from OpenML (id 1597)...")
            df = from_openml()
        except Exception as e:  # noqa: BLE001
            print(f"OpenML failed: {e}")
            if args.source == "openml":
                raise
    if df is None:
        print("Fetching from Kaggle...")
        df = from_kaggle(RAW_CSV.parent)

    df = df[COLUMNS].sort_values("Time", kind="mergesort").reset_index(drop=True)
    info = verify(df)
    df.to_csv(RAW_CSV, index=False)
    print(f"Saved {RAW_CSV} -> {info}")


if __name__ == "__main__":
    main()
