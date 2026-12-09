# Experiment log

Exported from the local MLflow store by `scripts/export_experiments.py`. Each row is
one logged run; `commit` is the git commit the run was made from. Re-runs are kept,
so the history (including superseded runs) stays visible.

## Model comparison (validation window)

| run | date (UTC) | commit | pr_auc | roc_auc | recall_at_p90 | recall_at_p95 | precision_at_k | brier |
|---|---|---|---|---|---|---|---|---|
| never_fraud | 2026-12-09 16:25 | `ba0c66e` | 0.0010 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0010 |
| logistic_regression | 2026-12-09 16:25 | `ba0c66e` | 0.7573 | 0.9733 | 0.6667 | 0.6140 | 1.0000 | 0.0365 |
| lightgbm_default | 2026-12-09 16:25 | `ba0c66e` | 0.7784 | 0.9759 | 0.7193 | 0.6842 | 1.0000 | 0.0005 |
| lightgbm_tuned | 2026-12-09 16:26 | `ba0c66e` | 0.7787 | 0.9727 | 0.7193 | 0.7193 | 0.9655 | 0.0004 |
| isolation_forest | 2026-12-09 16:26 | `ba0c66e` | 0.0240 | 0.9388 | 0.0000 | 0.0000 | 0.0000 | 0.0333 |
| never_fraud | 2026-12-09 16:27 | `dbd472a` | 0.0010 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0010 |
| logistic_regression | 2026-12-09 16:27 | `dbd472a` | 0.7573 | 0.9733 | 0.6667 | 0.6140 | 1.0000 | 0.0365 |
| lightgbm_default | 2026-12-09 16:27 | `dbd472a` | 0.7784 | 0.9759 | 0.7193 | 0.6842 | 1.0000 | 0.0005 |
| lightgbm_tuned | 2026-12-09 16:29 | `dbd472a` | 0.7787 | 0.9727 | 0.7193 | 0.7193 | 0.9655 | 0.0004 |
| isolation_forest | 2026-12-09 16:29 | `dbd472a` | 0.0240 | 0.9388 | 0.0000 | 0.0000 | 0.0000 | 0.0333 |
| never_fraud | 2026-12-09 16:29 | `b877cbf` | 0.0010 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0010 |
| logistic_regression | 2026-12-09 16:29 | `b877cbf` | 0.7573 | 0.9733 | 0.6667 | 0.6140 | 1.0000 | 0.0365 |
| lightgbm_default | 2026-12-09 16:29 | `b877cbf` | 0.7784 | 0.9759 | 0.7193 | 0.6842 | 1.0000 | 0.0005 |
| lightgbm_tuned | 2026-12-09 16:31 | `b877cbf` | 0.7787 | 0.9727 | 0.7193 | 0.7193 | 0.9655 | 0.0004 |
| isolation_forest | 2026-12-09 16:31 | `b877cbf` | 0.0240 | 0.9388 | 0.0000 | 0.0000 | 0.0000 | 0.0333 |

<details><summary>Parameters</summary>

- **never_fraud** (970c53f7): k=29, model=constant_0
- **logistic_regression** (b6c602fa): k=29, model=logreg, max_iter=3000, C=1.0, class_weight=balanced
- **lightgbm_default** (23895d42): k=29, model=lightgbm, class_weight=balanced
- **lightgbm_tuned** (3f70804d): k=29, model=lightgbm, subsample=0.7208087124730977, n_estimators=150, learning_rate=0.007714982356779974, colsample_bytree=0.5090411244429759, num_leaves=5, optuna_trials=50, reg_lambda=2.2652654770650726, scale_pos_weight=4.645768259570856, min_child_samples=43
- **isolation_forest** (2ee642cf): k=29, model=isolation_forest, n_estimators=300, contamination=auto
- **never_fraud** (505eafea): k=29, model=constant_0
- **logistic_regression** (c7870884): k=29, model=logreg, max_iter=3000, C=1.0, class_weight=balanced
- **lightgbm_default** (76451b0c): k=29, model=lightgbm, class_weight=balanced
- **lightgbm_tuned** (c028e39e): k=29, model=lightgbm, subsample=0.7208087124730977, n_estimators=150, learning_rate=0.007714982356779974, colsample_bytree=0.5090411244429759, num_leaves=5, optuna_trials=50, reg_lambda=2.2652654770650726, scale_pos_weight=4.645768259570856, min_child_samples=43
- **isolation_forest** (2f1b880d): k=29, model=isolation_forest, n_estimators=300, contamination=auto
- **never_fraud** (89ef2baa): k=29, model=constant_0
- **logistic_regression** (0965de7a): k=29, model=logreg, max_iter=3000, C=1.0, class_weight=balanced
- **lightgbm_default** (679fbce7): k=29, model=lightgbm, class_weight=balanced
- **lightgbm_tuned** (e9a8e625): k=29, model=lightgbm, subsample=0.7208087124730977, n_estimators=150, learning_rate=0.007714982356779974, colsample_bytree=0.5090411244429759, num_leaves=5, optuna_trials=50, reg_lambda=2.2652654770650726, scale_pos_weight=4.645768259570856, min_child_samples=43
- **isolation_forest** (73e4d6c9): k=29, model=isolation_forest, n_estimators=300, contamination=auto

</details>

## Calibrated model and threshold (validation window)

| run | date (UTC) | commit | pr_auc | roc_auc | recall_at_p90 | recall_at_p95 | precision_at_k | brier |
|---|---|---|---|---|---|---|---|---|
| lightgbm_tuned_calibrated | 2026-12-09 16:26 | `ba0c66e` | 0.7803 | 0.9788 | 0.7193 | 0.7193 | 0.9655 | 0.0003 |
| lightgbm_tuned_calibrated | 2026-12-09 16:29 | `dbd472a` | 0.7787 | 0.9727 | 0.7193 | 0.7193 | 0.9655 | 0.0003 |
| lightgbm_tuned_calibrated | 2026-12-09 16:31 | `b877cbf` | 0.7787 | 0.9727 | 0.7193 | 0.7193 | 0.9655 | 0.0003 |

<details><summary>Parameters</summary>

- **lightgbm_tuned_calibrated** (bec3390b): calibration=isotonic, threshold=0.75, review_cost=5.0, base_model=lightgbm_tuned
- **lightgbm_tuned_calibrated** (4c88db7c): calibration=platt, threshold=0.3965562255747318, review_cost=5.0, base_model=lightgbm_tuned
- **lightgbm_tuned_calibrated** (1506c0d7): calibration=platt, threshold=0.3965562255747318, review_cost=5.0, base_model=lightgbm_tuned

</details>

## Leakage experiment (train + validation only)

- run `b5b26d94` (2026-12-09 16:31, commit `b877cbf`)
  - cv_pr_auc: 
  - honest_time_split_pr_auc: 0.7787
  - random_split_pr_auc: 0.7679
  - smote_before_split_pr_auc: 0.9920
  - smote_before_split_real_rows_only_pr_auc: 0.6830
  - test_pr_auc: 
  - test_pr_auc_ci_high: 
  - test_pr_auc_ci_low: 
  - valid_pr_auc: 

<details><summary>Parameters</summary>

- **leakage_experiment** (b5b26d94): seeds=5, holdout_frac=0.25

</details>

## Final test evaluation (run once)

| run | date (UTC) | commit | pr_auc | roc_auc | recall_at_p90 | recall_at_p95 | precision_at_k | brier |
|---|---|---|---|---|---|---|---|---|
| final_test_evaluation | 2026-12-09 16:34 | `a02808c` | 0.7847 | 0.9814 | 0.7200 | 0.6800 | 1.0000 | 0.0004 |

<details><summary>Parameters</summary>

- **final_test_evaluation** (9aac864b): k=32, threshold=0.3965562255747318, review_cost=5.0, forced=False, n_boot=1000

</details>

