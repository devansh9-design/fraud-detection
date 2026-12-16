# Cardwatch · Credit card fraud detection

Rank transactions for review, inspect the five strongest SHAP contributions and compare score distributions across batches. FastAPI serves a browser dashboard and a calibrated LightGBM model trained on anonymized European card transactions.

[**Open Cardwatch**](https://cardwatch-fraud.onrender.com/) · [API docs](https://cardwatch-fraud.onrender.com/docs) · {{demo_link}} (Streamlit) · [Model card](docs/MODEL_CARD.md)

The free Render service may take a moment to wake up. Try the built-in sample or upload an anonymous CSV. Saved history requires [a PostgreSQL connection](#optional-postgresql-history).

{{ci_badge}}

![Cardwatch showing an enriched sample, a review queue and signed feature contributions](docs/cardwatch.png)

## Run the dashboard

With Docker installed, run these commands from the repository root.

```bash
docker build -t fraud-api .
docker run --rm -p 127.0.0.1:8000:8000 fraud-api
```

Open [Cardwatch](http://127.0.0.1:8000/) or [the API documentation](http://127.0.0.1:8000/docs). The image includes the model and sample. No training run or database is required. For native Python 3.12, install `requirements-api.txt` and run `uvicorn api.main:app`.

1. Filter by **Review** and pick a row. The chart explains the uncalibrated log-odds. The decision uses the calibrated probability.
2. Choose **Import CSV** and download the sample. Upload up to 1,000 rows (1 MB) with exactly `Time`, `V1` through `V28`, and `Amount`. Use only anonymous research data. Export preserves input order and omits the feature values.
3. Open **Monitoring** for the current score distribution. The sample deliberately includes extra fraud cases. Its review rate is unsuitable for estimating prevalence.

For batch API clients, send the CSV as the request body.

```bash
curl -fsS http://127.0.0.1:8000/sample.csv -o sample.csv
curl -fsS -H 'Content-Type: text/csv' --data-binary @sample.csv http://127.0.0.1:8000/batch
```

### Optional PostgreSQL history

Set `FRAUD_DATABASE_URL` in the server environment to a dedicated PostgreSQL database with table creation privileges. Pass it to Docker with `-e FRAUD_DATABASE_URL`. Use TLS for remote connections. To run the integration test, set `FRAUD_TEST_DATABASE_URL` to a separate disposable database.

Saving is opt-in per upload. An HTTP-only browser cookie scopes access to the ten latest saved batches. Stored fields include row probabilities, timestamp, threshold and model version. Raw uploads, filenames, amounts and feature vectors are excluded. Batches older than 30 days are hidden and purged on the next save. Use **Clear saved history** before clearing cookies. This browser-based demo has no user accounts.

The comparison reports total variation distance between two ten-bin probability histograms. A shift can reflect a different transaction mix. Confirm changes in accuracy separately using labeled outcomes.

## Results (test window, scored once)

The model was trained on the first {{t1_h}} h of data. Calibration and the threshold were set on the next window (up to {{t2_h}} h). Then the final {{t_hours}} h ({{t_rows}} transactions, {{t_frauds}} frauds) were scored **once** by `final_evaluation.py`. All 95% CIs come from {{n_boot}} bootstrap resamples. Every number below is read from a logged run by `scripts/build_docs.py`.

| metric | test value | 95% CI |
|---|---|---|
| **PR-AUC (average precision)** | **{{t_pr_auc}}** | {{t_pr_auc_ci}} |
| Recall at 90% precision | {{t_recall_at_p90}} | {{t_recall_at_p90_ci}} |
| Recall at 95% precision | {{t_recall_at_p95}} | {{t_recall_at_p95_ci}} |
| Precision@{{t_k}} (100 reviews/day scaled to the window) | {{t_precision_at_k}} | {{t_precision_at_k_ci}} |
| ROC-AUC (secondary, see notes) | {{t_roc_auc}} | {{t_roc_auc_ci}} |
| Brier score | {{t_brier}} | {{t_brier_ci}} |

**Money.** Cost model: a missed fraud costs its `Amount`, and a false alarm costs a {{review_cost}} analyst review. The threshold **{{threshold}}** minimised cost on validation.

| decision rule on test | flagged | frauds caught | false alarms | missed € | review € | **total cost** |
|---|---|---|---|---|---|---|
| no model (approve all) | 0 | 0 | 0 | {{cost_none}} | €0 | **{{cost_none}}** |
| default threshold 0.5 | {{t05_flagged}} | {{t05_tp}} | {{t05_fp}} | {{t05_missed}} | {{t05_review}} | **{{cost_t05}}** |
| **cost-based threshold {{threshold}}** | {{opt_flagged}} | {{opt_tp}} | {{opt_fp}} | {{opt_missed}} | {{opt_review}} | **{{cost_opt}}** |
| expected-cost rule *p × Amount > {{review_cost}}* | {{bayes_flagged}} | {{bayes_tp}} | {{bayes_fp}} | {{bayes_missed}} | {{bayes_review}} | **{{cost_bayes}}** |

- Compared with no model, the chosen threshold **saves {{save_none}} ({{save_none_pct}})**, 95% CI {{save_none_ci}}.
- Compared with the default 0.5 threshold, it saves **{{save_t05}}**, but the CI is {{save_t05_ci}}. On this data the 0.5 threshold was already close to optimal, and I report that as it is.
- The amount-aware rule (fixed in code before the test run, with no fitted parameter) saves {{save_bayes}} ({{save_bayes_pct}}). This is the case for calibrated probabilities: they make *p × Amount* an expected loss in euros.

![test cost](reports/figures/test_cost_vs_threshold.png)

## The leakage story: honest vs careless evaluation

The same tuned LightGBM was evaluated three ways, on train + validation only. The random setups were repeated over 5 seeds (MLflow run `{{lk_run}}`).

| setup | PR-AUC | ROC-AUC | recall @ 90% P | holdout fraud rate |
|---|---|---|---|---|
| **honest: train on the past, test on the future** | **{{lk_honest}}** | {{lk_h_roc}} | {{lk_h_r90}} | {{lk_h_rate}} |
| random stratified split | {{lk_random}} ± {{lk_random_sd}} | {{lk_rs_roc}} | {{lk_rs_r90}} | {{lk_rs_rate}} |
| **SMOTE before splitting** | **{{lk_smote}}** | {{lk_sm_roc}} | {{lk_sm_r90}} | {{lk_sm_rate}} |
| SMOTE before splitting, scored on real rows only | {{lk_smote_real}} | {{lk_smr_roc}} | {{lk_smr_r90}} | {{lk_smr_rate}} |

- **SMOTE before the split inflates PR-AUC by {{lk_smote_gain}} ({{lk_smote_ratio}})**, reporting {{lk_smote}} for a model whose real performance is lower. Synthetic frauds are interpolated from real ones, so near-copies of training frauds end up in the "test" set, which is also {{lk_sm_rate}} fraud instead of {{lk_h_rate}}. Score the same model on the real holdout rows only and it gets {{lk_smote_real}}, which is {{lk_smote_real_gap}} *below* the honest model, with recall at 90% precision of {{lk_smr_r90}}.
- **A random split did not inflate PR-AUC here** ({{lk_random_gap}}). These 2 days are fairly homogeneous, so a random split mainly adds variance (±{{lk_random_sd}} across seeds) and hides the time effects. It cannot answer the real question, "how will this do *tomorrow*?". Recall at 90% precision moved a lot between setups, which shows how fragile the high-precision end is with only {{va_frauds}} (time split) to ~{{lk_rs_frauds}} (random split) frauds per holdout.

## Architecture

```mermaid
flowchart LR
    A[OpenML / Kaggle<br/>creditcard.csv] -->|download_data.py<br/>rows, frauds, SHA-256| B[(data/raw)]
    B --> C[DuckDB SQL EDA<br/>sql/eda/*.sql]
    C --> R[reports/eda.md]
    B --> D[Time split<br/>train / valid / test]
    D --> E[train.py<br/>LogReg, LightGBM + Optuna,<br/>IsolationForest]
    E --> F[Calibration + cost threshold<br/>on validation]
    E -.->|params, metrics, commit| M[(MLflow)]
    F --> G[models/model.joblib<br/>features + model + calibrator + threshold]
    G --> H[final_evaluation.py<br/>test, once]
    H -.-> M
    G --> I[FastAPI /score<br/>Docker]
    G --> J[Streamlit demo<br/>Community Cloud]
```

## What's inside

| step | where |
|---|---|
| Verified download (OpenML first, Kaggle fallback, pinned checksum) | `scripts/download_data.py`, `data/checksums.json` |
| SQL EDA with window functions → [report](reports/eda.md) | `sql/eda/*.sql`, `scripts/run_eda.py` |
| Features: V1–V28, log amount, hour of day (+ sin/cos) | `src/fraud/features.py` |
| Chronological 60/20/20 split; test reachable only through one function | `src/fraud/data.py` |
| Models compared on validation → [experiment log](reports/experiments.md) | `scripts/train.py` |
| Leakage demo | `scripts/leakage_experiment.py` |
| One-time test evaluation, refuses a second run, logs every attempt | `scripts/final_evaluation.py`, `artifacts/final_evaluation_log.jsonl` |
| Scoring API, dashboard and optional history | `api/main.py`, `api/static/`, `api/history.py`, `Dockerfile` |
| Demo app | `app/Score_a_transaction.py`, `app/pages/1_Evaluation.py` |
| [Model card](docs/MODEL_CARD.md) · [Interview notes](docs/INTERVIEW-NOTES.md) | `docs/` |

### Validation comparison ({{va_rows}} transactions, {{va_frauds}} frauds)

{{valid_table}}

The LightGBM defaults were already strong. Optuna (50 trials, 4-fold time-series CV on train, CV PR-AUC {{v_cv}}) added little on validation, so I kept the tuned model and did not tune further against validation. IsolationForest has a ROC-AUC of {{v_iso_roc}} but a PR-AUC of {{v_iso_pr}}: a high ROC-AUC alone says little on data this imbalanced.

## Reproduce

```bash
make setup      # uv venv (Python 3.12) + pinned requirements
make data       # download + verify -> data/raw/creditcard.csv (gitignored)
make eda        # DuckDB queries -> reports/eda.md
make train      # validation comparison, Optuna, calibration, threshold, SHAP, leakage demo
make evaluate   # the one-time test evaluation (refuses to run twice without --force)
make api        # http://localhost:8000/docs
make app        # http://localhost:8501
make test
```

On Windows without `make`, run the commands in the [`Makefile`](Makefile) directly with `.venv\Scripts\python`. Docker: `docker build -t fraud-api . && docker run -p 8000:8000 fraud-api`.

```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" \
  -d '{"Time": 150000, "V1": -2.3, "V2": 1.9, ..., "V28": 0.1, "Amount": 99.9}'
# -> {"fraud_probability": ..., "decision": "review" | "approve", "threshold": ..., "top_reasons": [5 x SHAP]}
```

## Limitations (details in the [model card](docs/MODEL_CARD.md))

- **Only 2 days of data** from September 2013. The test window is {{t_hours}} hours with {{t_frauds}} frauds, so the CIs are wide, and weekly patterns, seasonality and long-term drift cannot be seen.
- **Anonymised features.** V1–V28 are PCA components. SHAP shows *which* component drives a score (the top 5 globally are {{shap_top5}}), but not what it means in business terms. Of the interpretable features, `log_amount` ranks #{{rank_log_amount}} and hour of day #{{rank_hour}} of {{n_features}}.
- **Night hours are never evaluated:** validation spans hours {{va_clock}} and test spans {{te_clock}}, so the high-risk night hours (EDA) appear only in training.
- The cost model is simple: fixed review cost, no chargeback fees, no customer friction cost.
- No demographic attributes exist, so fairness cannot be audited (see the model card).

## Tech stack

Python · DuckDB SQL · pandas · scikit-learn · LightGBM · Optuna · SHAP · MLflow · FastAPI · PostgreSQL · Pydantic · Streamlit · Docker · GitHub Actions · pytest · ruff

## Data and licence

*Credit Card Fraud Detection*, Machine Learning Group, Université Libre de Bruxelles (ULB) and Worldline. Published on Kaggle (`mlg-ulb/creditcardfraud`) under the **Open Database License (ODbL) 1.0**, and mirrored on OpenML (dataset 1597). The full raw dataset is excluded. `app/demo_transactions.csv` is a small sample redistributed under the same licence. Please cite:

> Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence (SSCI), 2015.

Model `{{model_version}}`, trained {{training_date}}, artifact {{model_size}}. Code: MIT.
