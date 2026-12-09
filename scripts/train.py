"""Train and compare models on the time-based validation window. Never touches test.

Logged to MLflow (one run per model) and to artifacts/validation_results.json:
  never_fraud, logistic_regression, lightgbm_default, lightgbm_tuned (Optuna, time-series
  CV on train), isolation_forest; then calibration + cost-based threshold for the chosen
  model, SHAP plots, and the deployable models/model.joblib.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud import tracking  # noqa: E402
from fraud.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DAILY_REVIEW_CAPACITY,
    FIGURES_DIR,
    MODELS_DIR,
    REVIEW_COST,
    SEED,
)
from fraud.cost import (  # noqa: E402
    best_threshold,
    confusion_costs,
    cost_curve,
    no_model_cost,
)
from fraud.data import compute_bounds, load_raw, load_splits  # noqa: E402
from fraud.features import MODEL_FEATURES, build_features, time_index  # noqa: E402
from fraud.metrics import all_metrics  # noqa: E402
from fraud.model import FraudModel, calibrate, fit_calibrator  # noqa: E402
from fraud.plotting import ACCENT, FRAUD, NORMAL, SERIES, TEXT_2, plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

LGBM_FIXED = {"random_state": SEED, "verbose": -1, "subsample_freq": 1, "n_jobs": -1}


def k_for_window(df: pd.DataFrame) -> int:
    """Daily review capacity scaled to the window's length (validation is < 1 day)."""
    hours = (df["Time"].max() - df["Time"].min()) / 3600
    return max(1, round(DAILY_REVIEW_CAPACITY * hours / 24))


def lgbm(params: dict):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(**{**LGBM_FIXED, **params})


def tune_lightgbm(train: pd.DataFrame, n_trials: int, n_splits: int = 4) -> tuple[dict, object]:
    import optuna
    from sklearn.metrics import average_precision_score
    from sklearn.model_selection import TimeSeriesSplit

    order = np.argsort(time_index(train).to_numpy())
    X = build_features(train).iloc[order].reset_index(drop=True)
    y = train["Class"].to_numpy()[order]
    folds = list(TimeSeriesSplit(n_splits=n_splits).split(X))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 400, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 300.0, log=True),
        }
        scores = []
        for i, (tr, va) in enumerate(folds):
            m = lgbm(params).fit(X.iloc[tr], y[tr])
            scores.append(average_precision_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
            trial.report(float(np.mean(scores)), i)
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study


def log_model_run(name: str, params: dict, y, p, k: int, extra: dict | None = None) -> dict:
    m = all_metrics(y, p, k=k)
    with tracking.run(name, stage="validation", params={**params, "k": k}):
        tracking.log_metrics(m, prefix="valid_")
        if extra:
            tracking.log_metrics(extra)
    print(f"{name:<24} PR-AUC {m['pr_auc']:.4f}  ROC-AUC {m['roc_auc']:.4f}  "
          f"R@P90 {m['recall_at_p90']:.3f}  P@{k} {m['precision_at_k']:.3f}")
    return m


# ---------------------------------------------------------------- plots
def plot_pr_comparison(y, scores: dict, path: Path) -> None:
    from sklearn.metrics import average_precision_score, precision_recall_curve

    fig, ax = plt.subplots(figsize=(7, 5))
    for (name, p), color in zip(scores.items(), SERIES, strict=False):
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=color, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    ax.axhline(y.mean(), color=TEXT_2, linestyle=":", linewidth=1)
    ax.text(0.01, y.mean() + 0.01, "never fraud / random", color=TEXT_2, fontsize=8)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Validation precision-recall curves")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_cost_curve(y, p, amount, t_best, path: Path, title: str) -> None:
    t, c = cost_curve(y, p, amount, REVIEW_COST, np.linspace(0, 1, 501))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, c / 1000, color=NORMAL)
    c_best = confusion_costs(y, p, amount, t_best, REVIEW_COST)["total_cost"]
    c_half = confusion_costs(y, p, amount, 0.5, REVIEW_COST)["total_cost"]
    ax.scatter([t_best], [c_best / 1000], color=FRAUD, s=60, zorder=3,
               label=f"chosen t = {t_best:.3f}: €{c_best:,.0f}")
    ax.scatter([0.5], [c_half / 1000], color=ACCENT, s=60, zorder=3,
               label=f"t = 0.5: €{c_half:,.0f}")
    ax.axhline(no_model_cost(y, amount) / 1000, color=TEXT_2, linestyle=":", linewidth=1,
               label=f"no model: €{no_model_cost(y, amount):,.0f}")
    ax.set_xlabel("threshold on calibrated fraud probability")
    ax.set_ylabel("total cost (€k)")
    ax.set_title(title)
    ax.set_ylim(0, no_model_cost(y, amount) * 1.6 / 1000)  # flag-everything end is off-scale
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_pr_point(y, p, t_best, path: Path, title: str) -> None:
    from sklearn.metrics import precision_recall_curve

    prec, rec, _ = precision_recall_curve(y, p)
    cc = confusion_costs(y, p, np.zeros(len(y)), t_best, 0)
    pt_p = cc["tp"] / max(cc["flagged"], 1)
    pt_r = cc["tp"] / max(y.sum(), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(rec, prec, color=NORMAL, label="model")
    ax.scatter([pt_r], [pt_p], color=FRAUD, s=70, zorder=3,
               label=f"chosen t = {t_best:.3f} (P {pt_p:.2f}, R {pt_r:.2f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_reliability(y, raw, cal, path: Path) -> None:
    """Fixed log-spaced bins: quantile bins all sit near 0 when fraud is 0.1% of rows."""
    edges = np.array([0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0 + 1e-9])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([1e-5, 1], [1e-5, 1], color=TEXT_2, linestyle=":", linewidth=1, label="perfect")
    for p, color, label in [(raw, NORMAL, "LightGBM raw"), (cal, FRAUD, "calibrated")]:
        idx = np.digitize(p, edges) - 1
        xs, ys = [], []
        for b in range(len(edges) - 1):
            m = idx == b
            if m.sum() >= 20:
                xs.append(p[m].mean())
                ys.append(max(y[m].mean(), 1e-5))
        ax.plot(xs, ys, marker="o", markersize=6, color=color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-5, 1.5)
    ax.set_ylim(1e-5, 1.5)
    ax.set_xlabel("mean predicted probability (log bins, >= 20 rows)")
    ax.set_ylabel("observed fraud rate")
    ax.set_title("Reliability on validation (calibrator fit in-sample)")
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def shap_plots(model: FraudModel, valid: pd.DataFrame) -> list[str]:
    import shap

    rng = np.random.default_rng(SEED)
    frauds = valid[valid.Class == 1]
    normals = valid[valid.Class == 0]
    sample = pd.concat([frauds, normals.iloc[rng.choice(len(normals), 3000, replace=False)]])
    sv, _, X = model.shap_values(sample)
    files = []

    imp = pd.Series(np.abs(sv).mean(0), index=MODEL_FEATURES).sort_values()
    top = imp.tail(15)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(top.index, top.values, color=NORMAL, height=0.7)
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    ax.set_title("Global feature importance (validation sample)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGURES_DIR / "shap_importance.png")
    plt.close(fig)
    files.append("shap_importance.png")

    plt.figure()
    shap.summary_plot(sv, X, max_display=15, show=False, plot_size=(8, 6))
    plt.title("SHAP summary (validation sample: all frauds + 3,000 normals)", loc="left")
    plt.savefig(FIGURES_DIR / "shap_beeswarm.png")
    plt.close("all")
    files.append("shap_beeswarm.png")

    top_v = [f for f in imp.index[::-1] if f.startswith("V")][0]
    for feat in ["log_amount", "hour", top_v]:
        j = MODEL_FEATURES.index(feat)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        colors = np.where(sample["Class"].to_numpy() == 1, FRAUD, NORMAL)
        ax.scatter(X[feat], sv[:, j], c=colors, s=8, alpha=0.6, linewidths=0)
        ax.scatter([], [], c=NORMAL, s=20, label="normal")
        ax.scatter([], [], c=FRAUD, s=20, label="fraud")
        ax.axhline(0, color=TEXT_2, linewidth=1)
        ax.set_xlabel(feat)
        ax.set_ylabel("SHAP value (log-odds)")
        ax.set_title(f"SHAP dependence: {feat}")
        ax.legend(fontsize=8)
        name = f"shap_dependence_{feat}.png"
        fig.savefig(FIGURES_DIR / name)
        plt.close(fig)
        files.append(name)
    imp.sort_values(ascending=False).to_csv(ARTIFACTS_DIR / "shap_importance.csv",
                                            header=["mean_abs_shap"])
    return files


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=50)
    args = ap.parse_args()
    assert args.trials <= 50, "keep the tuning light (<= 50 trials)"

    for d in (ARTIFACTS_DIR, FIGURES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    bounds = compute_bounds(raw)
    train, valid = load_splits(raw)
    bounds.to_json(ARTIFACTS_DIR / "split.json")
    Xt, yt = build_features(train), train["Class"].to_numpy()
    Xv, yv = build_features(valid), valid["Class"].to_numpy()
    amt_v = valid["Amount"].to_numpy()
    k = k_for_window(valid)
    print(f"train {len(train):,} rows / {yt.sum()} fraud; valid {len(valid):,} / {yv.sum()}; k={k}")

    results, scores = {}, {}

    # 1. never fraud
    p0 = np.zeros(len(yv))
    results["never_fraud"] = log_model_run("never_fraud", {"model": "constant_0"}, yv, p0, k)

    # 2. logistic regression (scaled, class-weighted)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    lr_params = {"C": 1.0, "class_weight": "balanced", "max_iter": 3000}
    lr = make_pipeline(StandardScaler(), LogisticRegression(**lr_params, random_state=SEED))
    lr.fit(Xt, yt)
    scores["logistic_regression"] = lr.predict_proba(Xv)[:, 1]
    results["logistic_regression"] = log_model_run(
        "logistic_regression", {"model": "logreg", **lr_params}, yv,
        scores["logistic_regression"], k)

    # 3. LightGBM, library defaults + class weights
    default_params = {"class_weight": "balanced"}
    m_def = lgbm(default_params).fit(Xt, yt)
    scores["lightgbm_default"] = m_def.predict_proba(Xv)[:, 1]
    results["lightgbm_default"] = log_model_run(
        "lightgbm_default", {"model": "lightgbm", **default_params}, yv,
        scores["lightgbm_default"], k)

    # 4. LightGBM tuned with Optuna on time-series CV inside train
    print(f"Optuna: {args.trials} trials, 4-fold TimeSeriesSplit on train ...")
    best_params, study = tune_lightgbm(train, args.trials)
    m_tuned = lgbm(best_params).fit(Xt, yt)
    scores["lightgbm_tuned"] = m_tuned.predict_proba(Xv)[:, 1]
    results["lightgbm_tuned"] = log_model_run(
        "lightgbm_tuned", {"model": "lightgbm", "optuna_trials": args.trials, **best_params},
        yv, scores["lightgbm_tuned"], k, extra={"cv_pr_auc": study.best_value})
    results["lightgbm_tuned"]["cv_pr_auc"] = study.best_value
    pd.DataFrame([{"trial": t.number, "cv_pr_auc": t.value, **t.params} for t in study.trials]
                 ).to_csv(ARTIFACTS_DIR / "optuna_trials.csv", index=False)

    # 5. IsolationForest (unsupervised, labels unused)
    from sklearn.ensemble import IsolationForest

    iso_params = {"n_estimators": 300, "contamination": "auto"}
    iso = IsolationForest(**iso_params, random_state=SEED, n_jobs=-1).fit(Xt)
    s_iso = -iso.score_samples(Xv)
    scores["isolation_forest"] = (s_iso - s_iso.min()) / (s_iso.max() - s_iso.min())
    results["isolation_forest"] = log_model_run(
        "isolation_forest", {"model": "isolation_forest", **iso_params}, yv,
        scores["isolation_forest"], k)

    # 6. choose the best supervised model by validation PR-AUC
    candidates = {"logistic_regression": lr, "lightgbm_default": m_def, "lightgbm_tuned": m_tuned}
    chosen = max(candidates, key=lambda n: results[n]["pr_auc"])
    print(f"chosen by validation PR-AUC: {chosen}")
    est = candidates[chosen]
    raw_v = scores[chosen]

    # 7. calibration: pick isotonic vs Platt by 5-fold CV Brier inside validation,
    #    then fit the winner on all of validation
    from sklearn.metrics import brier_score_loss
    from sklearn.model_selection import StratifiedKFold

    cv_brier = {}
    for method in ("isotonic", "platt"):
        oof = np.zeros(len(yv))
        for tr_i, te_i in StratifiedKFold(5, shuffle=True, random_state=SEED).split(raw_v, yv):
            oof[te_i] = calibrate(fit_calibrator(raw_v[tr_i], yv[tr_i], method), raw_v[te_i])
        cv_brier[method] = float(brier_score_loss(yv, oof))
    # Isotonic needs many positives; with ~60 validation frauds it overfits into coarse
    # steps. Prefer the 2-parameter Platt fit unless isotonic is clearly (>1%) better.
    cal_method = "isotonic" if cv_brier["isotonic"] < 0.99 * cv_brier["platt"] else "platt"
    calibrator = fit_calibrator(raw_v, yv, cal_method)
    p_cal = calibrate(calibrator, raw_v)
    print(f"calibration CV Brier: {cv_brier} -> {cal_method}")

    # 8. cost-based threshold on validation
    t_best, c_best = best_threshold(yv, p_cal, amt_v, REVIEW_COST)
    costs = {
        "no_model": {"total_cost": no_model_cost(yv, amt_v)},
        "threshold_0.5": confusion_costs(yv, p_cal, amt_v, 0.5, REVIEW_COST),
        "cost_optimal": confusion_costs(yv, p_cal, amt_v, t_best, REVIEW_COST),
    }
    print(f"threshold {t_best:.4f}: valid cost €{c_best:,.2f} "
          f"(no model €{costs['no_model']['total_cost']:,.2f}, "
          f"t=0.5 €{costs['threshold_0.5']['total_cost']:,.2f})")

    cal_metrics = all_metrics(yv, p_cal, k=k)
    with tracking.run(f"{chosen}_calibrated", stage="selection",
                      params={"base_model": chosen, "calibration": cal_method,
                              "review_cost": REVIEW_COST, "threshold": t_best}) as r:
        tracking.log_metrics(cal_metrics, prefix="valid_")
        tracking.log_metrics({f"cv_brier_{m}": v for m, v in cv_brier.items()})
        tracking.log_metrics({"valid_cost_optimal": c_best,
                              "valid_cost_t05": costs["threshold_0.5"]["total_cost"],
                              "valid_cost_no_model": costs["no_model"]["total_cost"]})
        selection_run_id = r.info.run_id

        # plots
        plot_pr_comparison(yv, {n: scores[n] for n in
                                ["logistic_regression", "lightgbm_default", "lightgbm_tuned",
                                 "isolation_forest"]}, FIGURES_DIR / "valid_pr_curves.png")
        plot_cost_curve(yv, p_cal, amt_v, t_best, FIGURES_DIR / "valid_cost_vs_threshold.png",
                        f"Validation: total cost vs threshold (review cost €{REVIEW_COST:g})")
        plot_pr_point(yv, p_cal, t_best, FIGURES_DIR / "valid_pr_chosen_point.png",
                      "Validation PR curve, chosen threshold")
        plot_reliability(yv, raw_v, p_cal, FIGURES_DIR / "valid_reliability.png")

        model = FraudModel(
            estimator=est,
            calibrator=calibrator,
            threshold=t_best,
            metadata={
                "model_version": f"1.0.0+{tracking.git_commit()[:7]}",
                "base_model": chosen,
                "params": best_params if chosen == "lightgbm_tuned" else {},
                "calibration": cal_method,
                "threshold": t_best,
                "review_cost_eur": REVIEW_COST,
                "training_date": date.today().isoformat(),
                "train_window_seconds": [float(train.Time.min()), float(train.Time.max())],
                "valid_window_seconds": [float(valid.Time.min()), float(valid.Time.max())],
                "train_rows": len(train), "train_frauds": int(yt.sum()),
                "valid_rows": len(valid), "valid_frauds": int(yv.sum()),
                "validation_metrics": {kk: round(v, 6) for kk, v in cal_metrics.items()},
                "validation_costs_eur": {kk: round(v["total_cost"], 2) for kk, v in costs.items()},
                "precision_at_k_k": k,
                "features": MODEL_FEATURES,
                "mlflow_run_id": selection_run_id,
                "git_commit": tracking.git_commit(),
                "seed": SEED,
            },
        )
        if chosen.startswith("lightgbm"):
            files = shap_plots(model, valid)
            print("SHAP plots:", files)
        model.save(MODELS_DIR / "model.joblib")
        size_mb = (MODELS_DIR / "model.joblib").stat().st_size / 1e6
        model.metadata["artifact_size_mb"] = round(size_mb, 3)
        model.save(MODELS_DIR / "model.joblib")
        (MODELS_DIR / "model_info.json").write_text(json.dumps(model.metadata, indent=2) + "\n")
        import mlflow

        mlflow.log_artifact(str(MODELS_DIR / "model_info.json"))
        mlflow.log_metric("artifact_size_mb", size_mb)

    out = {
        "split": {"t_train_end": bounds.t_train_end, "t_valid_end": bounds.t_valid_end,
                  "train_rows": len(train), "train_frauds": int(yt.sum()),
                  "valid_rows": len(valid), "valid_frauds": int(yv.sum())},
        "k": k,
        "models": results,
        "chosen": chosen,
        "best_params": best_params,
        "calibration": {"method": cal_method, "cv_brier": cv_brier,
                        "metrics_after": cal_metrics},
        "threshold": t_best,
        "review_cost": REVIEW_COST,
        "validation_costs": costs,
        "selection_run_id": selection_run_id,
        "git_commit": tracking.git_commit(),
    }
    (ARTIFACTS_DIR / "validation_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"saved models/model.joblib ({size_mb:.2f} MB) and artifacts/validation_results.json")


if __name__ == "__main__":
    main()
