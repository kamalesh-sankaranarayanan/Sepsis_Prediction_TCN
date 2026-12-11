# Stage 2 baseline comparison

Stage 2 uses the same patient-level train/validation split, training-only preprocessing, 120 time-aware channels, and first 72 rows as the locked TCN validation audit. The historical test set was not used. No production model or UI was changed.

## Validation results

| Model | Features | ROC-AUC | AP | Precision | Recall | F1 | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear logistic SGD | 120 | 0.6991 | 0.0235 | 2.46% | 84.45% | 4.78% | 1.0000 |
| Time-aware TCN, locked BCE | 120 | 0.8034 | **0.0695** | 9.47% | 23.64% | **13.53%** | 0.040946 |

The linear model was fit on 1,039,892 training hours using a balanced logistic-loss SGD classifier, then thresholded on validation data by maximum validation F1. Its high recall comes with 101,439 false positives and only 2.46% precision. The TCN has substantially better validation ranking and F1 under the same hourly cohort.

The baseline output is saved in `experiments_performance/performance_20261202T160216683485Z/baseline_comparison.json` and `.csv`.

## Package availability

`xgboost` and `lightgbm` are not installed. No packages were installed. A tree-boosting comparison is therefore explicitly not run; its absence is not treated as evidence for or against the TCN.

## Interpretation

This baseline establishes that the current TCN is adding measurable value over a simple linear model on the common validation cohort. It does not prove clinical utility or independent generalization. The comparison is validation-only and follows adaptive development, so a fresh external dataset is still required.

## Reproduction

```text
python -B -m src.baseline_comparison
```

This command reads the existing processed train/validation files, writes only to the isolated performance-study directory, and never loads test files.
