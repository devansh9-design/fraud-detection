"""Write app/demo_transactions.csv: a small sample of real test-window transactions for the
Streamlit demo (all test frauds + 400 random normal ones). Runs only after the final
evaluation is logged, so it cannot influence any modelling choice.

Data: ULB Credit Card Fraud Detection, ODbL 1.0 - redistributed sample, same licence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud.config import ARTIFACTS_DIR, SEED  # noqa: E402
from fraud.data import load_test_set  # noqa: E402

LOG = ARTIFACTS_DIR / "final_evaluation_log.jsonl"


def main() -> None:
    done = LOG.exists() and any(json.loads(x).get("status") == "completed"
                                for x in LOG.read_text().splitlines() if x.strip())
    if not done:
        sys.exit("Run scripts/final_evaluation.py first; the demo sample comes from test.")
    test = load_test_set()
    sample = pd.concat([
        test[test.Class == 1],
        test[test.Class == 0].sample(400, random_state=SEED),
    ]).sort_values("Time")
    sample.insert(0, "row_id", sample.index)
    out = ROOT / "app" / "demo_transactions.csv"
    sample.to_csv(out, index=False, float_format="%.6f")
    print(f"wrote {out} ({len(sample)} rows, {int(sample.Class.sum())} fraud)")


if __name__ == "__main__":
    main()
