"""Evaluation charts and a live cost-vs-threshold explorer on the test window."""

from __future__ import annotations

import numpy as np
import streamlit as st
from common import FIGURES, load_json, load_model, load_test_scores

from fraud.cost import confusion_costs, cost_curve, no_model_cost
from fraud.plotting import ACCENT, FRAUD, NORMAL, TEXT_2, plt

st.set_page_config(page_title="Evaluation", layout="wide")
st.title("Evaluation")
model = load_model()
scores = load_test_scores()
test = load_json("test_results.json")
leak = load_json("leakage_results.json")

st.header("Cost vs threshold (test window, live)")
if scores is None:
    st.info("Run `make evaluate` to produce artifacts/test_scores.parquet.")
else:
    y, p, amt = scores.y.to_numpy(), scores.p.to_numpy(), scores.amount.to_numpy()
    c1, c2 = st.columns(2)
    review_cost = c1.slider("Review cost per false alarm (€)", 0.5, 50.0,
                            float(model.metadata["review_cost_eur"]), 0.5)
    t = c2.slider("Threshold", 0.0, 1.0, float(model.threshold), 0.005, format="%.3f")
    cc = confusion_costs(y, p, amt, t, review_cost)
    base = no_model_cost(y, amt)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total cost", f"€{cc['total_cost']:,.0f}")
    m2.metric("Saved vs no model", f"€{base - cc['total_cost']:,.0f}")
    m3.metric("Frauds caught", f"{cc['tp']} / {int(y.sum())}")
    m4.metric("False alarms", f"{cc['fp']:,}")

    grid = np.linspace(0, 1, 401)
    _, costs = cost_curve(y, p, amt, review_cost, grid)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(grid, costs / 1000, color=NORMAL, label="total cost")
    ax.axhline(base / 1000, color=TEXT_2, linestyle=":", linewidth=1, label="no model")
    ax.scatter([t], [cc["total_cost"] / 1000], color=FRAUD, s=60, zorder=3, label="your threshold")
    ax.axvline(model.threshold, color=ACCENT, linewidth=1, label="chosen on validation")
    ax.set_xlabel("threshold")
    ax.set_ylabel("cost (€k)")
    ax.set_ylim(0, base * 1.6 / 1000)  # the flag-everything end is off-scale
    ax.legend(fontsize=8)
    st.pyplot(fig, clear_figure=True)
    st.caption("Moving the slider here is exploration only: the threshold was fixed on "
               "validation before the test window was scored.")

if leak:
    st.header("Honest vs careless evaluation")
    st.dataframe(
        [{"setup": r["setup"], "PR-AUC": round(r["pr_auc_mean"], 3),
          "ROC-AUC": round(r["roc_auc_mean"], 4),
          "holdout fraud rate": f"{r['holdout_fraud_rate']:.2%}"} for r in leak["summary"]],
        hide_index=True,
    )

st.header("Charts")
charts = [
    ("test_pr_chosen_point.png", "Test PR curve with the chosen threshold"),
    ("test_cost_vs_threshold.png", "Test cost vs threshold"),
    ("valid_pr_curves.png", "Model comparison on validation"),
    ("valid_reliability.png", "Calibration"),
    ("shap_importance.png", "Global SHAP importance"),
    ("shap_beeswarm.png", "SHAP summary"),
    ("shap_dependence_log_amount.png", "SHAP dependence: log amount"),
    ("shap_dependence_hour.png", "SHAP dependence: hour"),
]
cols = st.columns(2)
for i, (f, cap) in enumerate(charts):
    if (FIGURES / f).exists():
        cols[i % 2].image(str(FIGURES / f), caption=cap)
