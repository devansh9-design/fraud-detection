# Model card: card-transaction fraud scorer `{{model_version}}`

## Intended use

- **What it does:** scores one card transaction with a calibrated fraud probability, gives a decision (*review* or *approve*) at a cost-based threshold, and lists the top 5 SHAP reasons.
- **Intended users:** a fraud-operations team ranking transactions for analyst review. It is meant as a **portfolio and teaching artefact** that shows sound evaluation practice.
- **Not intended for:** automatically declining real customers' payments, any use on data other than this dataset's feature space, or any decision about individuals. The features are dataset-specific PCA components, so the model cannot be applied to new raw transaction data.

## Data

- *Credit Card Fraud Detection* (ULB Machine Learning Group and Worldline; ODbL 1.0), fetched from OpenML (dataset 1597) and verified by row count, fraud count, total amount and a canonical SHA-256 (`data/checksums.json`).
- 284,807 transactions by European cardholders over 2 days in September 2013. {{fraud_rate_pct}} are fraud, worth {{fraud_money}} ({{fraud_money_pct}} of the money moved).
- Inputs: `Time` (seconds since the first transaction), `Amount`, and V1–V28. The V-features are PCA components the publisher created to anonymise the data, and their meaning is not disclosed.
- Engineered features: `log_amount`, `hour` (`floor(Time/3600) % 24`; hour 0 is the start of collection, and the true clock offset is unknown), `hour_sin` and `hour_cos`. `Time` itself is not a model input.

## Split (chronological, by `Time`)

| window | hours since start | transactions | frauds | used for |
|---|---|---|---|---|
| train | 0 – {{t1_h}} | {{tr_rows}} | {{tr_frauds}} | fitting; Optuna time-series CV |
| validation | {{t1_h}} – {{t2_h}} | {{va_rows}} | {{va_frauds}} | model choice, calibration, threshold |
| test | {{t2_h}} – end ({{t_hours}} h) | {{t_rows}} | {{t_frauds}} | one final evaluation (logged run `{{test_run_id}}`, commit `{{test_commit}}`) |

The cut points are timestamps, so tied timestamps never straddle a boundary. Features are stateless row-wise transforms, so nothing is fitted on later windows. `final_evaluation.py` refuses a second run without `--force` and logs every attempt to `artifacts/final_evaluation_log.jsonl`.

## Model

- LightGBM with class weighting (`scale_pos_weight`), tuned with Optuna (50 trials, TPE, seed 42) on 4-fold `TimeSeriesSplit` inside the training window: {{best_params}}.
- Calibration: **{{cal_method}}** scaling, fitted on validation scores. Isotonic and Platt were compared by 5-fold CV Brier inside validation (isotonic {{brier_iso}}, Platt {{brier_platt}}). Isotonic is used only if it wins by more than 1%, because with ~60 positives it overfits into coarse steps.
- The final model is trained on the training window only and **not refit on train + validation**, so the calibrator and threshold stay valid for the exact model being served.
- Artifact size: {{model_size}}. One joblib file holds the feature code reference, the model, the calibrator, the threshold and the metadata.

## Metrics

Validation (choice of model):

{{valid_table}}

**Test (once), with 95% bootstrap CIs ({{n_boot}} resamples):**

| metric | value | 95% CI |
|---|---|---|
| PR-AUC | {{t_pr_auc}} | {{t_pr_auc_ci}} |
| Recall @ 90% precision | {{t_recall_at_p90}} | {{t_recall_at_p90_ci}} |
| Recall @ 95% precision | {{t_recall_at_p95}} | {{t_recall_at_p95_ci}} |
| Precision@{{t_k}} | {{t_precision_at_k}} | {{t_precision_at_k_ci}} |
| ROC-AUC | {{t_roc_auc}} | {{t_roc_auc_ci}} |
| Brier | {{t_brier}} | {{t_brier_ci}} |

`k` = a daily review capacity of 100, scaled to the window's length ({{t_hours}} h → {{t_k}}).

## Decision threshold and cost assumptions

- A missed fraud costs its transaction `Amount`. A false alarm costs a **{{review_cost}}** review (set with `FRAUD_REVIEW_COST`). Caught frauds and correctly approved transactions cost nothing. This is a simplification: real teams also count review cost on true positives, chargeback fees and customer friction.
- The threshold **{{threshold}}** minimises total cost on validation (validation cost {{v_cost_opt}}, against {{v_cost_t05}} at 0.5 and {{v_cost_none}} with no model). Cost is flat between neighbouring scores, so the middle of the tied range is used.
- Test: total cost {{cost_opt}} at the chosen threshold, against {{cost_t05}} at 0.5 and {{cost_none}} with no model. Saving vs no model: {{save_none}} (CI {{save_none_ci}}). Saving vs 0.5: {{save_t05}} (CI {{save_t05_ci}}, **not significant**).
- A per-transaction rule *flag if p × Amount > review cost* costs {{cost_bayes}} on test. It would be the next thing to validate (see limitations).

## Explanations

SHAP TreeExplainer values are in the log-odds space of the uncalibrated LightGBM. The calibrator is monotonic, so the ranking of reasons is unchanged. Globally the strongest drivers are {{shap_top5}}. `log_amount` ranks #{{rank_log_amount}} and hour of day #{{rank_hour}} of {{n_features}}. Since V1–V28 are anonymised, an explanation such as "V14 = −9 raised the risk" points to a pattern but **cannot be turned into a reason a customer or regulator would accept**.

## Limitations

- **Two days of data.** No weekly cycle, holidays or seasonality, and the model has not been tested on drift over longer horizons. Fraud tactics change, so expect decay. The test window has only {{t_frauds}} frauds, hence the wide CIs.
- **Distribution shift is already visible:** the fraud rate differs between day 1 and day 2 (see `reports/eda.md`, section 7).
- **Anonymised features:** domain checks are not possible (merchant, country, device, velocity). The publisher most likely fitted the PCA on the *whole* dataset (the documentation does not say otherwise), which would be a small leak across windows that we cannot remove.
- **Hour of day** is relative to the start of collection, not a true local time.
- **Night hours are never evaluated.** Validation covers hours {{va_clock}} and test covers hours {{te_clock}} of day 2, so the high-fraud night hours (the highest rate is at hour {{top_hour}}: {{top_hour_rate}}) appear only in training. Performance at night is unknown.
- **The amount-aware rule** was not part of the validation-selected policy. It was pre-specified in code before the test run, but it should be validated on new data before use.
- **Labels** are as provided. Real fraud labels arrive late (chargebacks) and some fraud is never labelled.

## Fairness

The dataset has no demographic or protected attributes, and no proxy we could audit (such as location or age). **Fairness cannot be assessed**, and its absence here proves nothing. A production version would need group-level error rates (false-alarm burden by customer segment) on data that carries those attributes, under appropriate privacy and legal review.

## Monitoring (recommended for production)

Track the input drift (PSI per feature, with weekly alerts), the score distribution and flag rate, precision of reviewed cases (fast feedback), and recall once chargebacks mature (slow feedback). Check calibration monthly, and retrain plus re-pick the threshold on a rolling time-based split. See `docs/INTERVIEW-NOTES.md`.
