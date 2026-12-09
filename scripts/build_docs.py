"""Render README.md, docs/MODEL_CARD.md and docs/INTERVIEW-NOTES.md from templates.

Every number is read from the logged artifacts (artifacts/*.json, reports/eda_tables,
models/model_info.json); templates hold `{{name}}` placeholders and no metrics.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts"
T = ROOT / "docs" / "templates"
DEMO_URL = os.environ.get("DEMO_URL", "https://fraud-detection-2qunnw3iw7zt37ovpeahur.streamlit.app/")
REPO_URL = os.environ.get("REPO_URL", "https://github.com/devansh9-design/fraud-detection")


def eur(x: float) -> str:
    return f"−€{-x:,.0f}" if x < 0 else f"€{x:,.0f}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def values() -> dict[str, str]:
    val = json.loads((A / "validation_results.json").read_text())
    test = json.loads((A / "test_results.json").read_text())
    leak = json.loads((A / "leakage_results.json").read_text())
    info = json.loads((ROOT / "models" / "model_info.json").read_text())
    ci = test["bootstrap_ci"]
    c = test["costs"]
    lk = {r["setup"]: r for r in leak["summary"]}
    shap_imp = pd.read_csv(A / "shap_importance.csv", index_col=0)
    ranks = {f: i + 1 for i, f in enumerate(shap_imp.index)}
    eda = ROOT / "reports" / "eda_tables"
    money = pd.read_csv(eda / "04_fraud_money_share.csv").iloc[0]
    amt = pd.read_csv(eda / "03_amount_distribution.csv").set_index("class")
    hourly = pd.read_csv(eda / "02_hourly_fraud.csv").sort_values("rate_rank")

    v: dict[str, str] = {}
    for name in ["pr_auc", "roc_auc", "recall_at_p90", "recall_at_p95", "precision_at_k"]:
        v[f"t_{name}"] = f3(ci[name]["value"])
        v[f"t_{name}_ci"] = f"{f3(ci[name]['ci_low'])}–{f3(ci[name]['ci_high'])}"
    v["t_recall_at_p90_pct"] = pct(ci["recall_at_p90"]["value"], 0)
    v["t_brier"] = f"{ci['brier']['value']:.5f}"
    v["t_brier_ci"] = f"{ci['brier']['ci_low']:.5f}–{ci['brier']['ci_high']:.5f}"
    v["n_boot"] = str(test["n_boot"])
    v["t_rows"] = f"{test['test_rows']:,}"
    v["t_frauds"] = str(test["test_frauds"])
    v["t_hours"] = f"{test['test_window_hours']:.1f}"
    v["t_k"] = str(test["k"])
    v["threshold"] = f3(test["threshold"])
    v["review_cost"] = f"€{test['review_cost']:g}"
    v["cost_none"] = eur(c["no_model"]["total_cost"])
    v["cost_t05"] = eur(c["threshold_0.5"]["total_cost"])
    v["cost_opt"] = eur(c["cost_optimal_threshold"]["total_cost"])
    v["cost_bayes"] = eur(c["expected_cost_rule_p_x_amount"]["total_cost"])
    for key, src in [("t05", "threshold_0.5"), ("opt", "cost_optimal_threshold")]:
        for f in ["tp", "fp", "fn", "flagged"]:
            v[f"{key}_{f}"] = str(c[src][f])
        v[f"{key}_missed"] = eur(c[src]["missed_fraud_amount"])
        v[f"{key}_review"] = eur(c[src]["false_alarm_cost"])
    bz = c["expected_cost_rule_p_x_amount"]
    v["bayes_flagged"] = str(bz["flagged"])
    bayes_fp = round(bz["false_alarm_cost"] / test["review_cost"])
    v["bayes_fp"] = str(bayes_fp)
    v["bayes_tp"] = str(bz["flagged"] - bayes_fp)
    v["bayes_missed"] = eur(c["expected_cost_rule_p_x_amount"]["missed_fraud_amount"])
    v["bayes_review"] = eur(c["expected_cost_rule_p_x_amount"]["false_alarm_cost"])
    v["save_none"] = eur(test["saving_vs_no_model"])
    v["save_none_ci"] = (f"{eur(ci['saving_vs_no_model']['ci_low'])}–"
                         f"{eur(ci['saving_vs_no_model']['ci_high'])}")
    v["save_none_pct"] = pct(test["saving_vs_no_model"] / c["no_model"]["total_cost"], 0)
    v["save_t05"] = eur(test["saving_vs_t05"])
    v["save_t05_ci"] = f"{eur(ci['saving_vs_t05']['ci_low'])} to {eur(ci['saving_vs_t05']['ci_high'])}"
    bayes_save = c["no_model"]["total_cost"] - c["expected_cost_rule_p_x_amount"]["total_cost"]
    v["save_bayes"] = eur(bayes_save)
    v["save_bayes_pct"] = pct(bayes_save / c["no_model"]["total_cost"], 0)
    v["test_run_id"] = test["run_id"][:8]
    v["test_commit"] = test["git_commit"][:7]

    s = val["split"]
    v["tr_rows"], v["tr_frauds"] = f"{s['train_rows']:,}", str(s["train_frauds"])
    v["va_rows"], v["va_frauds"] = f"{s['valid_rows']:,}", str(s["valid_frauds"])
    v["t1_h"] = f"{s['t_train_end'] / 3600:.1f}"
    v["t2_h"] = f"{s['t_valid_end'] / 3600:.1f}"
    v["va_k"] = str(val["k"])
    v["va_clock"] = f"{int(s['t_train_end'] / 3600) % 24}–{int(s['t_valid_end'] / 3600) % 24}"
    v["te_clock"] = f"{int(s['t_valid_end'] / 3600) % 24}–24"
    rows = ["| model | PR-AUC | ROC-AUC | recall @ 90% P | recall @ 95% P | precision@k | Brier |",
            "|---|---|---|---|---|---|---|"]
    for name, m in val["models"].items():
        rows.append(f"| {name} | {f3(m['pr_auc'])} | {f3(m['roc_auc'])} | "
                    f"{f3(m['recall_at_p90'])} | {f3(m['recall_at_p95'])} | "
                    f"{f3(m['precision_at_k'])} | {m['brier']:.4f} |")
    ca = val["calibration"]["metrics_after"]
    rows.append(f"| **{val['chosen']} + {val['calibration']['method']} (chosen)** | "
                f"{f3(ca['pr_auc'])} | {f3(ca['roc_auc'])} | {f3(ca['recall_at_p90'])} | "
                f"{f3(ca['recall_at_p95'])} | {f3(ca['precision_at_k'])} | {ca['brier']:.5f} |")
    v["valid_table"] = "\n".join(rows)
    vm = val["models"]
    v["v_lr"] = f3(vm["logistic_regression"]["pr_auc"])
    v["v_lgb_def"] = f3(vm["lightgbm_default"]["pr_auc"])
    v["v_lgb"] = f3(vm["lightgbm_tuned"]["pr_auc"])
    v["v_cv"] = f3(vm["lightgbm_tuned"]["cv_pr_auc"])
    v["v_iso_pr"] = f3(vm["isolation_forest"]["pr_auc"])
    v["v_iso_roc"] = f3(vm["isolation_forest"]["roc_auc"])
    v["v_never_pr"] = f"{vm['never_fraud']['pr_auc']:.4f}"
    v["cal_method"] = val["calibration"]["method"].capitalize()
    v["brier_iso"] = f"{val['calibration']['cv_brier']['isotonic']:.7f}"
    v["brier_platt"] = f"{val['calibration']['cv_brier']['platt']:.7f}"
    vc = val["validation_costs"]
    v["v_cost_none"] = eur(vc["no_model"]["total_cost"])
    v["v_cost_t05"] = eur(vc["threshold_0.5"]["total_cost"])
    v["v_cost_opt"] = eur(vc["cost_optimal"]["total_cost"])
    bp = val["best_params"]
    v["best_params"] = ", ".join(f"`{k}={round(x, 4) if isinstance(x, float) else x}`"
                                 for k, x in bp.items())

    h = lk["honest_time_split"]
    rs = lk["random_split"]
    sm = lk["smote_before_split"]
    smr = lk["smote_before_split_real_rows_only"]
    v["lk_honest"] = f3(h["pr_auc_mean"])
    v["lk_random"] = f3(rs["pr_auc_mean"])
    v["lk_random_sd"] = f3(rs["pr_auc_std"])
    v["lk_smote"] = f3(sm["pr_auc_mean"])
    v["lk_smote_real"] = f3(smr["pr_auc_mean"])
    v["lk_smote_gain"] = f"+{sm['pr_auc_mean'] - h['pr_auc_mean']:.3f}"
    v["lk_smote_ratio"] = pct(sm["pr_auc_mean"] / h["pr_auc_mean"] - 1, 0)
    v["lk_smote_real_gap"] = f"{abs(smr['pr_auc_mean'] - h['pr_auc_mean']):.3f}"
    v["lk_rs_frauds"] = str(round(rs["holdout_fraud_rate"] * s["valid_rows"]))
    v["lk_random_gap"] = f"{rs['pr_auc_mean'] - h['pr_auc_mean']:+.3f}"
    v["lk_h_r90"] = f3(h["recall_at_p90_mean"])
    v["lk_rs_r90"] = f3(rs["recall_at_p90_mean"])
    v["lk_sm_r90"] = f3(sm["recall_at_p90_mean"])
    v["lk_smr_r90"] = f3(smr["recall_at_p90_mean"])
    v["lk_h_roc"] = f3(h["roc_auc_mean"])
    v["lk_rs_roc"] = f3(rs["roc_auc_mean"])
    v["lk_sm_roc"] = f3(sm["roc_auc_mean"])
    v["lk_smr_roc"] = f3(smr["roc_auc_mean"])
    v["lk_sm_rate"] = pct(sm["holdout_fraud_rate"], 0)
    v["lk_run"] = leak["run_id"][:8]
    v["lk_h_rate"] = pct(h["holdout_fraud_rate"], 2)
    v["lk_rs_rate"] = pct(rs["holdout_fraud_rate"], 2)
    v["lk_smr_rate"] = pct(smr["holdout_fraud_rate"], 2)

    v["shap_top5"] = ", ".join(shap_imp.index[:5])
    v["rank_log_amount"] = str(ranks["log_amount"])
    v["rank_hour"] = str(min(ranks["hour"], ranks["hour_sin"], ranks["hour_cos"]))
    v["n_features"] = str(len(shap_imp))

    v["fraud_money"] = eur(money["fraud_amount"])
    v["fraud_money_pct"] = f"{money['fraud_pct_of_amount']:.3f}%"
    v["fraud_rate_pct"] = f"{money['fraud_pct_of_count']:.3f}%"
    v["med_fraud"] = f"€{amt.loc['fraud', 'median']:.2f}"
    v["med_normal"] = f"€{amt.loc['normal', 'median']:.2f}"
    v["mean_fraud"] = f"€{amt.loc['fraud', 'mean']:.2f}"
    top = hourly.iloc[0]
    v["top_hour"] = str(int(top["hour_of_day"]))
    v["top_hour_rate"] = f"{top['fraud_rate_pct']:.2f}%"

    v["model_version"] = info["model_version"]
    v["training_date"] = info["training_date"]
    v["model_size"] = f"{info['artifact_size_mb'] * 1000:.0f} KB"
    v["demo_url"] = DEMO_URL or "_(link added after deployment)_"
    v["demo_link"] = f"[**Live demo**]({DEMO_URL})" if DEMO_URL else "Live demo: _(deploying)_"
    v["repo_url"] = REPO_URL or "<this repo>"
    v["ci_badge"] = (f"[![CI]({REPO_URL}/actions/workflows/ci.yml/badge.svg)]"
                     f"({REPO_URL}/actions/workflows/ci.yml)") if REPO_URL else ""
    return v


def render(template: Path, out: Path, v: dict[str, str]) -> None:
    text = template.read_text(encoding="utf-8")
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)) - set(v))
    if missing:
        sys.exit(f"{template.name}: unknown placeholders {missing}")
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: v[m.group(1)], text)
    header = "<!-- Generated by scripts/build_docs.py from docs/templates; edit the template. -->\n"
    out.write_text(header + text, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


def main() -> None:
    v = values()
    render(T / "README.md", ROOT / "README.md", v)
    render(T / "MODEL_CARD.md", ROOT / "docs" / "MODEL_CARD.md", v)
    render(T / "INTERVIEW-NOTES.md", ROOT / "docs" / "INTERVIEW-NOTES.md", v)


if __name__ == "__main__":
    main()
