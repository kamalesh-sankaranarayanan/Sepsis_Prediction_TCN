# Controlled performance study — audit and bounded search status

This isolated run did not modify the production model, UI, split manifest, labels, or historical artifacts. The test set was not loaded for candidate selection and remains a previously examined development test set, not an untouched independent test set.

## Metric audit (completed)

- Validation cohort: 6,050 patients, 223,640 valid hours, 3,029 positive hours, prevalence **1.3544%**.
- Training retained-72 cohort: 28,235 patients, 1,039,892 valid hours, 14,275 positive hours, prevalence **1.3727%**.
- Saved BCE validation predictions reproduced exactly from the locked checkpoint.
- Raw `SepsisLabel` sequences matched all 6,050 processed validation patients.
- Patient IDs are disjoint across train, validation and test manifests.
- Padding is excluded by the sequence mask before every metric.
- AP is sklearn average precision; ROC-AUC, precision, recall, F1 and confusion counts were independently recomputed.
- The threshold is selected from validation PR thresholds only. Threshold changes leave AP and ROC-AUC unchanged.
- BCE training AP is 0.084809 versus validation AP 0.069542. Validation AP was still rising at epoch 6; this is a descriptive gap, not proof of overfitting or underfitting.

## Validation threshold trade-off

The locked maximum-F1 threshold gives precision 9.47%, recall 23.64%, F1 13.53%. Validation-only alternatives give recall 30.01% / precision 8.29% / F1 12.99%; recall 50.02% / precision 5.81% / F1 10.41%; recall 70.06% / precision 3.84% / F1 7.29%; and recall 90.16% / precision 2.31% / F1 4.50%. These are operating-point trade-offs, not PR-AUC improvements.

## Controlled candidates completed

The preserved reference candidates and new reduced positive-weight candidates were evaluated on the identical validation cohort:

| Candidate | Validation AP | Validation F1 |
|---|---:|---:|
| BCE (locked original) | 0.069542 | 0.135273 |
| Weighted BCE (preserved E1) | 0.069200 | 0.136824 |
| Focal (preserved) | 0.064422 | 0.136739 |
| 0.125 × training positive weight | 0.069309 | 0.137106 |
| 0.25 × training positive weight | 0.067776 | 0.134217 |
| 0.5 × training positive weight | 0.066558 | 0.130572 |

None of these candidates exceeds locked BCE validation AP. The 0.125 candidate has slightly higher validation F1, but selection remains by AP as specified.

## Resource-bounded stages

The focal `(alpha=0.75, gamma=1)` exploratory fit reached epoch 4 with AP 0.064165 and F1 0.127485; its fourth epoch required approximately 582 seconds on the CPU-only host. It was stopped at a durable checkpoint to avoid an unbounded multi-hour search. The remaining focal variant, balanced sampling, sequence-length retraining, hyperparameter variants and multi-seed candidate repeats are explicitly **not completed** in this run. No best candidate is claimed and no production promotion is allowed.

All partial checkpoints and recovery states remain in this directory. The safe next validation step is to run the remaining stages on a GPU or a longer controlled compute window, then lock any candidate only by validation AP and evaluate it on the historical test set once for descriptive comparison.

## Validation-only context audit

The locked BCE checkpoint was also scored causally at several retained-history caps. This evaluates context and cohort composition; it is not retraining:

| Input rows scored | Valid hours | Positive prevalence | AP | F1 |
|---:|---:|---:|---:|---:|
| 48 | 213,266 | 1.200% | 0.0506 | 0.1099 |
| 72 | 223,640 | 1.354% | 0.0695 | 0.1353 |
| 96 | 226,716 | 1.505% | 0.0915 | 0.1654 |
| Full | 234,037 | 1.787% | 0.1103 | 0.1835 |

Longer-history values cannot be called an improvement: they contain later patient hours, different positive prevalence and more supplied labels. A proper sequence-length experiment must train each candidate under its cap and compare on a predeclared common cohort or report the cohort change explicitly. Detailed values are in `sequence_length_validation.csv`.

Artifacts: `metric_audit.json`, `reference_operating_points.csv`, `reference_threshold_grid.csv`, candidate histories/checkpoints/recovery states, `protocol.json`, `preservation.json`, and `tests/test_performance_study.py` / `tests/test_performance_recovery.py`.
