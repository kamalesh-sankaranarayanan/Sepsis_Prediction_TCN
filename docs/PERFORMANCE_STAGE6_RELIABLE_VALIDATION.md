# Stage 6 reliable validation

The selected hourly BCE configuration was evaluated with seeds 42, 43 and 44 on the same fixed patient-level split. Thresholds and checkpoints were selected from validation data only. Individual results are preserved in `experiments_final/final_20261130T055449279861Z/seed_results.json`.

## Validation mean and sample SD

| Metric | Mean | Sample SD |
|---|---:|---:|
| ROC-AUC | 0.79887 | 0.00637 |
| Average precision | 0.06796 | 0.00195 |
| Precision | 9.22% | 0.54 percentage points |
| Recall | 24.75% | 3.26 percentage points |
| F1 | 13.37% | 0.17 percentage points |

## Historical test mean and sample SD

These test values are descriptive only. The historical test set was previously examined during development and is not an untouched independent test set.

| Metric | Mean | Sample SD |
|---|---:|---:|
| ROC-AUC | 0.79042 | 0.00916 |
| Average precision | 0.06615 | 0.00069 |
| Precision | 8.90% | 0.68 percentage points |
| Recall | 22.45% | 3.55 percentage points |
| F1 | 12.66% | 0.46 percentage points |

No statistical significance claim is made. Seed 42 participated in the earlier loss selection, so these are conditional descriptive variability estimates. No seed was chosen using test performance.

## Individual historical test results

| Seed | ROC-AUC | AP | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.79568 | 0.06694 | 8.61% | 20.72% | 12.17% |
| 43 | 0.79574 | 0.06575 | 8.40% | 26.54% | 12.76% |
| 44 | 0.77985 | 0.06574 | 9.68% | 20.10% | 13.06% |

The seed spread is meaningful for recall and F1, while AP is comparatively stable. This supports reporting seed variability instead of presenting seed 42 as a single definitive score.

## Reproduction

```text
python -B -m src.complete_study --resume final_20261130T055449279861Z
```

The existing saved checkpoints and predictions are reused. No production model is replaced by this report. A genuinely untouched external dataset is still required for independent confirmation.
