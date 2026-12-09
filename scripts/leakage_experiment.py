"""What goes wrong with a careless evaluation. Uses only train + validation (never test).

Same model (the tuned LightGBM params from artifacts/validation_results.json), three setups:
  honest       : fit on the train window, score the later validation window (time split)
  random_split : pool train+valid, random stratified split of the same holdout size
  smote_first  : SMOTE on the pool, THEN random split (synthetic frauds built from
                 holdout neighbours leak into training, and vice versa)
Random setups are repeated over 5 seeds; mean and std are reported.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud import tracking  # noqa: E402
from fraud.config import ARTIFACTS_DIR, SEED  # noqa: E402
from fraud.data import load_splits  # noqa: E402
from fraud.features import build_features  # noqa: E402
from fraud.metrics import recall_at_precision  # noqa: E402

SEEDS = [SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4]


def model(params, seed):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(**params, random_state=seed, subsample_freq=1, verbose=-1, n_jobs=-1)


def score(y, p) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    return {"pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "recall_at_p90": recall_at_precision(y, p, 0.90),
            "holdout_fraud_rate": float(np.mean(y))}


def main() -> None:
    from imblearn.over_sampling import SMOTE
    from sklearn.model_selection import train_test_split

    vr = json.loads((ARTIFACTS_DIR / "validation_results.json").read_text())
    params = vr["best_params"]
    train, valid = load_splits()
    Xt, yt = build_features(train), train.Class.to_numpy()
    Xv, yv = build_features(valid), valid.Class.to_numpy()
    X_pool = pd.concat([Xt, Xv], ignore_index=True)
    y_pool = np.concatenate([yt, yv])
    test_size = len(valid) / (len(train) + len(valid))

    rows = []
    honest = score(yv, model(params, SEED).fit(Xt, yt).predict_proba(Xv)[:, 1])
    rows.append({"setup": "honest_time_split", "seed": SEED, **honest})

    for s in SEEDS:
        a_tr, a_te, b_tr, b_te = train_test_split(X_pool, y_pool, test_size=test_size,
                                                  stratify=y_pool, random_state=s)
        p = model(params, s).fit(a_tr, b_tr).predict_proba(a_te)[:, 1]
        rows.append({"setup": "random_split", "seed": s, **score(b_te, p)})

        Xs, ys = SMOTE(random_state=s).fit_resample(X_pool, y_pool)
        is_synth = np.r_[np.zeros(len(X_pool), bool), np.ones(len(Xs) - len(X_pool), bool)]
        idx = np.arange(len(Xs))
        i_tr, i_te = train_test_split(idx, test_size=test_size, stratify=ys, random_state=s)
        m = model(params, s).fit(Xs.iloc[i_tr], ys[i_tr])
        p = m.predict_proba(Xs.iloc[i_te])[:, 1]
        rows.append({"setup": "smote_before_split", "seed": s, **score(ys[i_te], p)})
        real = ~is_synth[i_te]
        rows.append({"setup": "smote_before_split_real_rows_only", "seed": s,
                     **score(ys[i_te][real], p[real])})

    df = pd.DataFrame(rows)
    summary = df.groupby("setup", sort=False).agg(
        pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
        roc_auc_mean=("roc_auc", "mean"),
        recall_at_p90_mean=("recall_at_p90", "mean"),
        holdout_fraud_rate=("holdout_fraud_rate", "mean"), runs=("seed", "count"),
    ).reset_index()
    h = summary.set_index("setup").loc["honest_time_split", "pr_auc_mean"]
    summary["pr_auc_inflation_vs_honest"] = summary["pr_auc_mean"] - h
    summary["pr_auc_ratio_vs_honest"] = summary["pr_auc_mean"] / h
    print(summary.to_string(index=False))

    with tracking.run("leakage_experiment", stage="leakage",
                      params={"seeds": len(SEEDS), "holdout_frac": round(test_size, 4)}) as r:
        for row in summary.itertuples():
            tracking.log_metrics({f"{row.setup}_pr_auc": row.pr_auc_mean,
                                  f"{row.setup}_roc_auc": row.roc_auc_mean,
                                  f"{row.setup}_recall_at_p90": row.recall_at_p90_mean})
        run_id = r.info.run_id
    df.to_csv(ARTIFACTS_DIR / "leakage_runs.csv", index=False)
    out = {"run_id": run_id, "git_commit": tracking.git_commit(), "params": params,
           "summary": summary.to_dict(orient="records")}
    (ARTIFACTS_DIR / "leakage_results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
