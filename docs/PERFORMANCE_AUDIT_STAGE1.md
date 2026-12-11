# Stage 1 performance audit

Date: 2026-12-08

This audit is validation-only. It does not change the production model, UI, labels, split manifest, processed patients, historical reports, or saved checkpoints. The historical test set was not opened for this audit; it has already been examined during development and is not an untouched independent test set.

## Scope and source artifacts

The audit uses the locked BCE validation checkpoint and predictions in `experiments_final/final_20261130T055449279861Z`, the validation audit in `experiments_performance/performance_20261202T160216683485Z/metric_audit.json`, the processed validation files, and the raw validation PSV labels. The existing evaluator in `src/study.py` computes sklearn average precision, ROC-AUC, thresholded precision/recall/F1, and confusion counts over `y[mask]`; padded rows are excluded. `best_f1_threshold` searches validation precision-recall thresholds only.

## Verified metric and data checks

- Validation: **6,050 patients**, **223,640 valid hours**, **3,029 positive hours**, prevalence **1.3544%**.
- Retained-72 training cohort: 28,235 patients, 1,039,892 valid hours, 14,275 positive hours, prevalence **1.3727%**.
- Saved validation predictions reproduce from the locked checkpoint.
- All 6,050 processed validation label sequences match raw `SepsisLabel` values.
- Patient IDs are disjoint across train, validation and test manifests.
- Padding masks and patient boundaries are applied before metrics and model loss.
- The current threshold, `0.0409460962`, is selected from validation predictions using maximum F1. No test threshold was used.
- Observation masks are preserved from original missingness; elapsed-time recurrence is checked before the time-aware model consumes data.
- TCN convolutions are causal. Attention, when used by E2, masks future keys and padded rows.

## Score distributions and errors

At the locked validation threshold:

| Group | Count | Mean score | Median | 90th percentile |
|---|---:|---:|---:|---:|
| Positive labels | 3,029 | 0.0297 | 0.0232 | 0.0575 |
| Negative labels | 220,611 | 0.0098 | 0.0053 | 0.0250 |
| True positives | 716 | 0.0673 | 0.0545 | 0.1181 |
| False negatives | 2,313 | 0.0181 | 0.0157 | 0.0355 |
| False positives | 6,841 | 0.0593 | 0.0506 | 0.0894 |
| True negatives | 213,770 | 0.0083 | 0.0050 | 0.0208 |

The positive and negative score distributions overlap substantially. This is a verified reason that increasing recall creates many false positives. The false-negative median is below the threshold, while false positives have scores well above it; threshold movement alone cannot separate these populations.

## Patient-length and cohort pattern

The locked checkpoint was evaluated causally on the same validation patients with different retained-history caps. These are context/cohort audits, not retrained sequence-length candidates:

| Rows scored | Valid hours | Positive prevalence | AP | ROC-AUC | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 213,266 | 1.200% | 0.0506 | 0.7893 | 7.09% | 24.49% | 10.99% |
| 72 | 223,640 | 1.354% | 0.0695 | 0.8034 | 9.47% | 23.64% | 13.53% |
| 96 | 226,716 | 1.505% | 0.0915 | 0.8164 | 13.74% | 20.79% | 16.54% |
| Full | 234,037 | 1.787% | 0.1103 | 0.8297 | 12.85% | 32.06% | 18.35% |

Longer-history scores cannot be called an improvement because later hours and positive prevalence change. They do show that the retained 72-row input cap is a high-value hypothesis for a properly matched retraining study.

Within the retained 72-hour validation window, 327 of 6,050 patients have any positive hour. The 72-row cohort contains 1,536 patients with 1–24 rows, 3,208 with 25–48 rows, and 1,306 with 49–72 rows. Positive hours and alerts are therefore concentrated in unequal patient-length groups; aggregate hourly metrics hide this heterogeneity.

## Training behavior

For locked BCE, validation AP progressed from 0.0488 at epoch 1 to 0.0695 at epoch 6. Training AP at the final threshold was 0.0848 versus validation AP 0.0695, a gap of 0.0153. This indicates some generalization gap, but the continuing validation improvement means the six-epoch budget does not prove classic overfitting; under-convergence remains plausible. A longer-budget, validation-monitored run is warranted before changing capacity or regularization.

## Existing novelty evidence

The matched historical test comparison remains the appropriate architecture evidence and is preserved in `experiments_ablations`:

| Model | Representation | Test AP | Test F1 |
|---|---|---:|---:|
| E0 | Clinical + missingness | 0.063286 | 0.123039 |
| E1 | E0 + elapsed time | **0.069242** | **0.132052** |
| E2 | E1 + causal attention | 0.066409 | 0.125212 |

This supports a measured elapsed-time contribution in that matched historical comparison, while causal attention did not improve the saved E2 test result. The comparison is descriptive because the historical test set was examined during development. It does not justify claiming attention improves prediction.

## Five most important potential causes of poor performance

1. **Extreme hourly class imbalance.** Only 1.35% of retained validation hours are positive. A small number of false positives dominates precision and AP; accuracy is not informative.
2. **Score overlap and weak ranking separation.** Positive and negative score distributions overlap, with 2,313 false negatives and 6,841 false positives at the validation-F1 threshold. Threshold tuning exposes a precision–recall trade-off but cannot create ranking information.
3. **The 72-row input cap.** The context audit shows materially different behavior as later history is included. This is a strong candidate bottleneck, but requires a matched retraining study because prevalence changes with the cohort.
4. **Possible under-convergence.** Validation AP was still increasing at epoch 6. The training–validation AP gap is real but not large enough to distinguish underfitting from ordinary generalization without a controlled longer-budget run.
5. **Target and cohort heterogeneity.** The task predicts hourly shifted labels across patients with very different retained lengths; only 327 validation patients have a positive hour within the retained window. Aggregated hourly AP mixes patient histories, observation patterns, and care-context shortcuts, which can limit transfer and produce unstable patient-level recall.

## Highest-value next experiments

1. Train 48/72/96/full-history candidates under the same architecture, seed, optimizer and validation protocol, then compare them on a predeclared common cohort with prevalence reported separately.
2. Run the strongest length candidate for at least three seeds and select by validation AP.
3. Use a validation-only calibration/operating-point analysis after ranking is locked; do not describe this as an AP improvement.
4. Compare simple patient-hour baselines (regularized logistic regression and, if available, gradient boosting) on the same validation rows to establish whether the TCN adds value.
5. Evaluate patient-level recall and length-stratified metrics alongside hourly metrics.

No improved production model is selected by this Stage 1 audit. The current production checkpoint and UI remain unchanged.
