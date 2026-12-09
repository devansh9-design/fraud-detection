"""Streamlit demo: score a real test-window transaction and see why."""

from __future__ import annotations

import shap
import streamlit as st
from common import load_demo, load_json, load_model

from fraud.config import RAW_FEATURES
from fraud.features import MODEL_FEATURES
from fraud.plotting import plt

st.set_page_config(page_title="Fraud detection demo", layout="wide")
model = load_model()
demo = load_demo()
test = load_json("test_results.json")

st.title("Card fraud scoring demo")
st.caption(
    "LightGBM trained on the first ~33 h of the ULB credit-card dataset, calibrated and "
    "thresholded on the next ~7 h, evaluated once on the final ~8 h. "
    "These transactions come from that untouched test window."
)
if test:
    c1, c2, c3, c4 = st.columns(4)
    ci = test["bootstrap_ci"]
    c1.metric("Test PR-AUC", f"{ci['pr_auc']['value']:.3f}",
              help=f"95% CI {ci['pr_auc']['ci_low']:.3f}-{ci['pr_auc']['ci_high']:.3f}")
    c2.metric("Recall @ 90% precision", f"{ci['recall_at_p90']['value']:.1%}")
    c3.metric("Threshold (cost-based)", f"{test['threshold']:.3f}")
    c4.metric("Saved vs no model (test)", f"€{test['saving_vs_no_model']:,.0f}")

st.divider()
left, right = st.columns([1, 1.3])
with left:
    st.subheader("1. Pick a transaction")
    kind = st.radio("Show", ["fraud", "normal", "all"], horizontal=True)
    pool = demo if kind == "all" else demo[demo.Class == (1 if kind == "fraud" else 0)]
    options = pool["row_id"].tolist()
    labels = {r.row_id: f"#{r.row_id}  €{r.Amount:,.2f}  {'FRAUD' if r.Class else 'normal'}"
              for r in pool.itertuples()}
    rid = st.selectbox("Transaction", options, format_func=labels.get)
    row = demo[demo.row_id == rid].iloc[0]

    st.subheader("2. Adjust (optional)")
    amount = st.number_input("Amount (€)", 0.0, 30000.0, float(row.Amount), step=1.0)
    hour0 = int(row.Time // 3600) % 24
    hour = st.slider("Hour of day", 0, 23, hour0,
                     help="Hour 0 = start of data collection (clock offset unknown)")
    tx = row[RAW_FEATURES].copy()
    tx["Amount"] = amount
    tx["Time"] = float(row.Time) - hour0 * 3600 + hour * 3600
    tx_df = tx.to_frame().T.astype(float)
    st.caption(f"True label: **{'fraud' if row.Class else 'normal'}**")

with right:
    st.subheader("3. Score and decision")
    p = float(model.predict_proba(tx_df)[0])
    flagged = p >= model.threshold
    a, b = st.columns(2)
    a.metric("Fraud probability (calibrated)", f"{p:.2%}")
    b.metric("Decision", "REVIEW" if flagged else "approve",
             delta=f"threshold {model.threshold:.3f}", delta_color="off")
    exp_loss = p * amount
    st.caption(f"Expected loss if approved: p × amount = €{exp_loss:,.2f} "
               f"(review cost €{model.metadata['review_cost_eur']:g}).")

    sv, base, X = model.shap_values(tx_df)
    explanation = shap.Explanation(values=sv[0], base_values=base, data=X.iloc[0].to_numpy(),
                                   feature_names=MODEL_FEATURES)
    plt.figure()
    shap.plots.waterfall(explanation, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7, 5)
    st.pyplot(fig, clear_figure=True)
    st.caption(
        "SHAP waterfall in log-odds of the uncalibrated LightGBM model (the calibrator is "
        "monotonic, so the ranking of reasons is the same). V1-V28 are anonymised PCA "
        "components: they show *which* hidden pattern drove the score, not what it means."
    )
    top = model.top_reasons(tx_df, k=5)[0]
    st.table([{"feature": r["feature"], "value": round(r["value"], 3),
               "SHAP": round(r["shap"], 3), "effect": r["direction"]} for r in top])

with st.expander("About the data and limits"):
    st.markdown(
        "- Dataset: *Credit Card Fraud Detection*, ULB Machine Learning Group (ODbL 1.0); "
        "Dal Pozzolo et al., 2015.\n"
        "- Only 2 days of September 2013 European transactions; V1-V28 are PCA components.\n"
        "- Not for real decisions: no drift monitoring and no demographic fairness audit "
        "are possible on this data."
    )
