"""The one and only look at the test window.

Refuses to run a second time unless --force is given. Every invocation, including
refused ones, is appended to artifacts/final_evaluation_log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fraud import tracking  # noqa: E402
from fraud.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DAILY_REVIEW_CAPACITY,
    FIGURES_DIR,
    MODELS_DIR,
    SEED,
)
from fraud.cost import (  # noqa: E402
    confusion_costs,
    expected_cost_decision,
    no_model_cost,
)
from fraud.data import load_test_set  # noqa: E402
from fraud.metrics import (  # noqa: E402
    all_metrics,
    bootstrap_ci,
    precision_at_k,
    recall_at_precision,
)
from fraud.model import FraudModel  # noqa: E402

LOG = ARTIFACTS_DIR / "final_evaluation_log.jsonl"
N_BOOT = 1000


def log_event(event: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    event = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "git_commit": tracking.git_commit(), **event}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def previous_completed_runs() -> int:
    if not LOG.exists():
        return 0
    return sum(json.loads(line).get("status") == "completed"
               for line in LOG.read_text(encoding="utf-8").splitlines() if line.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="run again even though the test set was already used")
    args = ap.parse_args()

    done = previous_completed_runs()
    if done and not args.force:
        log_event({"status": "refused", "reason": f"{done} completed run(s) already logged"})
        sys.exit(f"Refusing: the test set was already evaluated {done} time(s); see {LOG}. "
                 "Re-running after looking at test results is how test leakage starts. "
                 "Use --force only if you understand that.")
    log_event({"status": "started", "forced": args.force})

    model = FraudModel.load(MODELS_DIR / "model.joblib")
    test = load_test_set()
    y = test["Class"].to_numpy()
    amount = test["Amount"].to_numpy()
    p = model.predict_proba(test)
    t = model.threshold
    c = model.metadata["review_cost_eur"]
    hours = (test.Time.max() - test.Time.min()) / 3600
    k = max(1, round(DAILY_REVIEW_CAPACITY * hours / 24))

    point = all_metrics(y, p, k=k)

    def saving(base_fn):
        return lambda yy, pp, amount: (
            base_fn(yy, pp, amount) - confusion_costs(yy, pp, amount, t, c)["total_cost"])

    def no_model(yy, pp, amount):
        return no_model_cost(yy, amount)

    def at_half(yy, pp, amount):
        return confusion_costs(yy, pp, amount, 0.5, c)["total_cost"]

    fns = {
        "pr_auc": lambda yy, pp, amount: all_metrics(yy, pp, k)["pr_auc"],
        "roc_auc": lambda yy, pp, amount: all_metrics(yy, pp, k)["roc_auc"],
        "recall_at_p90": lambda yy, pp, amount: recall_at_precision(yy, pp, 0.90),
        "recall_at_p95": lambda yy, pp, amount: recall_at_precision(yy, pp, 0.95),
        "precision_at_k": lambda yy, pp, amount: precision_at_k(yy, pp, k),
        "brier": lambda yy, pp, amount: float(np.mean((pp - yy) ** 2)),
        "saving_vs_no_model": saving(no_model),
        "saving_vs_t05": saving(at_half),
    }
    ci = bootstrap_ci(y, p, fns, n_boot=N_BOOT, seed=SEED, extra={"amount": amount})

    bayes_flag = expected_cost_decision(p, amount, c)
    bayes = {"flagged": int(bayes_flag.sum()),
             "missed_fraud_amount": float(amount[(y == 1) & ~bayes_flag].sum()),
             "false_alarm_cost": float(((y == 0) & bayes_flag).sum() * c)}
    bayes["total_cost"] = bayes["missed_fraud_amount"] + bayes["false_alarm_cost"]
    costs = {
        "no_model": {"total_cost": no_model_cost(y, amount), "flagged": 0},
        "threshold_0.5": confusion_costs(y, p, amount, 0.5, c),
        "cost_optimal_threshold": confusion_costs(y, p, amount, t, c),
        "expected_cost_rule_p_x_amount": bayes,
    }

    from train import plot_cost_curve, plot_pr_point

    plot_pr_point(y, p, t, FIGURES_DIR / "test_pr_chosen_point.png",
                  "Test PR curve, threshold chosen on validation")
    plot_cost_curve(y, p, amount, t, FIGURES_DIR / "test_cost_vs_threshold.png",
                    f"Test: total cost vs threshold (review cost €{c:g})")

    with tracking.run("final_test_evaluation", stage="test",
                      params={"threshold": t, "review_cost": c, "n_boot": N_BOOT, "k": k,
                              "forced": args.force}) as r:
        tracking.log_metrics(point, prefix="test_")
        tracking.log_metrics({f"test_{n}_ci_low": v["ci_low"] for n, v in ci.items()})
        tracking.log_metrics({f"test_{n}_ci_high": v["ci_high"] for n, v in ci.items()})
        tracking.log_metrics({f"test_cost_{n}": v["total_cost"] for n, v in costs.items()})
        run_id = r.info.run_id

    out = {
        "run_id": run_id,
        "git_commit": tracking.git_commit(),
        "model_version": model.metadata.get("model_version"),
        "test_rows": len(test), "test_frauds": int(y.sum()),
        "test_window_hours": round(float(hours), 2), "k": k,
        "threshold": t, "review_cost": c,
        "metrics": point, "bootstrap_ci": ci, "n_boot": N_BOOT,
        "costs": costs,
        "saving_vs_no_model": costs["no_model"]["total_cost"]
        - costs["cost_optimal_threshold"]["total_cost"],
        "saving_vs_t05": costs["threshold_0.5"]["total_cost"]
        - costs["cost_optimal_threshold"]["total_cost"],
    }
    (ARTIFACTS_DIR / "test_results.json").write_text(json.dumps(out, indent=2) + "\n")
    # per-row scores for the Streamlit "cost vs threshold" slider (no raw features)
    import pandas as pd

    pd.DataFrame({"y": y.astype("int8"), "p": p.astype("float32"),
                  "amount": amount.astype("float32")}).to_parquet(
        ARTIFACTS_DIR / "test_scores.parquet", index=False)
    log_event({"status": "completed", "forced": args.force, "mlflow_run_id": run_id,
               "pr_auc": point["pr_auc"]})
    print(json.dumps({k2: out[k2] for k2 in ["metrics", "costs", "saving_vs_no_model",
                                               "saving_vs_t05"]}, indent=2))


if __name__ == "__main__":
    main()
