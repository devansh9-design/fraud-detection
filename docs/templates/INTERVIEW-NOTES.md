# Interview notes

Numbers here are rendered from the logged runs, like the README.

## Why PR-AUC, not accuracy or ROC-AUC

- **Accuracy.** Only {{fraud_rate_pct}} of transactions are fraud, so "never fraud" scores 99.8% accuracy and catches nothing. Its PR-AUC is the base rate ({{v_never_pr}} on validation).
- **ROC-AUC** plots the true-positive rate against the *false-positive rate*. With ~57,000 normal transactions, 1% FPR means ~570 false alarms, which swamps a team reviewing ~100 a day, yet the ROC curve barely moves. My IsolationForest shows this: **ROC-AUC {{v_iso_roc}}, but PR-AUC {{v_iso_pr}}**. That looks excellent on ROC and is useless in practice.
- **PR-AUC (average precision)** summarises precision against recall. Both are measured on the positive class, so they show what an analyst experiences: "of the cases I review, how many are fraud, and how much fraud do I catch?". I also report **recall at fixed precision** (90%/95%) and **precision@k** (k = review capacity), which match how a fraud team works.

## Why a time-based split

A model is used on *future* transactions, so the evaluation should copy that: train on the past and score the future. A random split mixes time, so the model "sees the future" (fraud campaigns that span both sides of the split) and the score is not tied to a deployment date. Here the fraud rate already changes between day 1 and day 2. In this dataset a random split did not inflate PR-AUC much ({{lk_random}} ± {{lk_random_sd}} vs {{lk_honest}}). But on longer data with real drift it typically does, and even here it cannot answer "how will it do tomorrow?". I also tuned with `TimeSeriesSplit` *inside* train, so hyperparameter search followed the same rule.

## How SMOTE leaks when applied before splitting

SMOTE creates a synthetic fraud by interpolating between a real fraud and one of its nearest fraud neighbours. If you oversample **before** splitting:

1. A synthetic point in the test set lies on a line between two real frauds that are probably in the training set, so the model is tested on near-copies of its training data.
2. The test set now has the *resampled* class balance ({{lk_sm_rate}} fraud). PR-AUC depends on prevalence, so it rises even with no leakage at all.

My numbers: SMOTE-before-split reports **PR-AUC {{lk_smote}}** against **{{lk_honest}}** honest ({{lk_smote_gain}}). On the real holdout rows only, the same model scores **{{lk_smote_real}}**, worse than the honest model, with recall at 90% precision of {{lk_smr_r90}}. The rule: resample **only the training fold**, after splitting and inside each CV fold. Better still, use class weights, as I did.

## Calibration and the cost-based threshold

- Class weighting (and SMOTE) distort probabilities: the scores rank well but are not frequencies. **Calibration** maps a score to "the share of transactions with this score that are fraud". I fitted it on validation and compared isotonic with Platt by CV Brier ({{brier_iso}} vs {{brier_platt}}). I prefer Platt (2 parameters) unless isotonic clearly wins, because with ~60 frauds isotonic overfits into a few steps, which made the threshold choice coarse.
- **Cost of a threshold t:** `Cost(t) = sum of Amount over frauds with p < t + c × (number of normals with p ≥ t)`, with c = {{review_cost}}. I evaluate it at every distinct score (vectorised with sorting and cumulative sums) and take the minimum on validation: **t = {{threshold}}**. Cost is flat between neighbouring scores, so I take the middle of the tied range.
- **Why calibration matters for cost:** with calibrated p, the expected loss of approving is `p × Amount`, and of reviewing it is `c`. The Bayes-optimal per-transaction rule is to **flag if p × Amount > c**, a threshold that depends on the amount. On test it cost {{cost_bayes}}, against {{cost_opt}} for the single threshold and {{cost_none}} for no model. This only works if p is a real probability.
- **Honest caveat:** the cost-based threshold beat 0.5 by only {{save_t05}} on test (CI {{save_t05_ci}}). The big win is over no model: {{save_none}} saved ({{save_none_pct}}).

## What SHAP does and doesn't tell you with PCA features

- **Does:** additive, per-prediction attributions in log-odds. Each reason is "this feature value moved the score up or down by this much from the average". Globally the model relies on {{shap_top5}}. `log_amount` ranks #{{rank_log_amount}} and hour #{{rank_hour}}. The `log_amount` dependence plot shows very small amounts (under about €4) raising risk, mid-range amounts lowering it slightly, and large amounts (over about €270) raising it slightly. **The hour effect cannot be checked:** validation covers only hours {{va_clock}} and test covers {{te_clock}}, so the night hours where EDA shows the highest fraud rates never appear outside training. I found this from the dependence plot, and it is a real limitation of a 2-day dataset.
- **Doesn't:** V14 is a linear mix of unknown original variables, so "V14 = −9" is not a business reason ("new device", "foreign merchant"). SHAP is also not causal: it explains *the model*, not the world. Correlated features share credit unpredictably. My values are for the uncalibrated model, but the calibration is monotonic, so the order of reasons holds.
- What I would tell a stakeholder: "The model flags this transaction because it matches the hidden pattern most associated with past fraud (V14 strongly negative). The amount adds a little."

## How I'd monitor drift in production

1. **Inputs:** PSI or KS per feature (V-features, amount, hour) against the training window, daily, with an alert at PSI > 0.2.
2. **Scores:** the distribution of p and the flag rate per day; a sudden jump in flags means analyst overload.
3. **Fast labels:** analyst outcomes on reviewed cases give precision within hours.
4. **Slow labels:** chargebacks arrive weeks later, so recall and PR-AUC lag. Compute them on matured cohorts.
5. **Calibration:** expected vs observed fraud by score decile, monthly. Recalibrate first, since it is cheap and keeps the threshold meaningful.
6. **Retraining:** a rolling time-based split, with the champion and challenger compared on the most recent window, and the threshold re-picked with the current review cost.

## 10 likely interview questions

1. **Why not accuracy?** The baseline that predicts no fraud scores 99.8% and catches nothing. I use PR-AUC, recall at fixed precision and precision@k.
2. **Your PR-AUC is {{t_pr_auc}}. Is that good?** The no-skill baseline equals the fraud rate (~{{v_never_pr}}). In operational terms, at 90% precision it catches {{t_recall_at_p90_pct}} of frauds (CI {{t_recall_at_p90_ci}}). The wide CI reflects only {{t_frauds}} test frauds.
3. **How did you avoid leakage?** A chronological split with timestamp cut points, stateless features, time-series CV for tuning, calibration and threshold on validation only, and a test set reachable only through one function. A script refuses to score it twice, and a unit test checks that no other code calls it.
4. **Why LightGBM over logistic regression?** Higher validation PR-AUC ({{v_lgb}} vs {{v_lr}}), nonlinear interactions, robust to scaling, fast, and exact SHAP with TreeExplainer. Logistic regression stayed as a strong, interpretable baseline.
5. **Tuning barely helped. Why keep it?** It was cheap (50 trials) and done properly with time-series CV. The CV score showed the defaults were already near the plateau ({{v_lgb_def}} vs {{v_lgb}} on validation). I did not tune against validation to squeeze out more.
6. **How did you pick the threshold?** By minimising the euro cost on validation: missed fraud = Amount, false alarm = {{review_cost}}. It is {{threshold}}, and it saves {{save_none}} against no model on test.
7. **Why calibrate?** Class weighting distorts probabilities. Calibrated p allows expected-loss decisions (p × Amount), meaningful thresholds when costs change, and trustworthy numbers in the API. On test the amount-aware rule cost {{cost_bayes}} vs {{cost_opt}}.
8. **What is the biggest weakness?** Two days of data and anonymised features: no drift testing and no business-readable reasons. I would want months of data with raw features (merchant, device, velocity).
9. **How would you handle class imbalance besides weights?** Undersample the majority class within training folds (then correct the probabilities, as Dal Pozzolo et al. show), use focal loss, or apply SMOTE strictly inside the training fold. I showed what goes wrong when it is not.
10. **How would you deploy and serve it?** One artifact (features + model + calibrator + threshold), loaded once at FastAPI startup, Pydantic validation of all 30 inputs, `/model-info` for versioning, Docker, CI running tests on a fixture model, plus the monitoring above and shadow mode before go-live.
