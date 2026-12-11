# Stage 5 early-warning audit

The existing horizon experiments were audited without retraining. They are separate from hourly-label classification and use first-positive-label targets. Inputs contain current/past rows only; full-record future labels are used only to construct targets and censoring decisions.

## Target definition

For each patient, a row is positive when the first supplied positive `SepsisLabel` occurs within the next 6 or 12 rows. Post-transition rows are removed. Patients positive at their first recorded row are left-censored and excluded. Nonmonotone labels are excluded. Negative rows require enough recorded follow-up to establish no event in the horizon. The 72-row input cap remains in force.

This predicts a supplied label transition. PhysioNet labels already begin six hours before the clinical onset definition, so these experiments do not prove six or twelve hours of warning before clinical onset.

## Eligibility and validation metrics

| Horizon | Eligible train | Eligible validation | Eligible historical test | Validation AP | Validation ROC-AUC | Validation precision | Validation recall | Validation F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 hours | 27,937 | 5,985 | 5,988 | 0.04056 | 0.75567 | 12.02% | 11.84% | 11.93% |
| 12 hours | 27,443 | 5,873 | 5,874 | 0.10328 | 0.76060 | 19.58% | 16.57% | 17.95% |

The 12-hour AP is not directly comparable with the 6-hour AP or hourly AP because the target, eligible rows, prevalence and censoring differ.

## Historical test metrics

These values were saved after validation selection and are reported descriptively. The historical test split was previously examined during development and is not an untouched independent test set.

| Horizon | AP | ROC-AUC | Precision | Recall | F1 | Positive hours |
|---:|---:|---:|---:|---:|---:|---:|
| 6 hours | 0.03574 | 0.75150 | 7.67% | 6.97% | 7.30% | 1,506 |
| 12 hours | 0.07838 | 0.75253 | 16.16% | 12.72% | 14.24% | 2,783 |

## Censoring and interpretation

For 6 hours, validation excludes 65 left-censored patients and retains 375 observed-transition records. For 12 hours, validation excludes 65 left-censored and 112 insufficient-follow-up patients, retaining 375 observed-transition records. Test exclusions are 63 for 6 hours and 177 for 12 hours. These exclusions change the population and must be reported with every metric.

The saved warning analysis reports exact-horizon sensitivity and sensitivity at any available alert row before the first positive label. It does not reinterpret labels as clinical-onset times. Future labels are never supplied to the model as inputs.

## Source and reproduction

- Target construction: `src/completion_data.py`, `horizon_target`
- Training/evaluation orchestration: `src/complete_study.py`
- Saved results: `experiments_final/final_20261130T055449279861Z/horizon_results.json`
- Warning timing: `experiments_final/final_20261130T055449279861Z/warning_metrics.json`

No new horizon model was promoted. The correct conclusion is that separate future-label tasks are feasible and measurable, but their recall is modest and they are not validated clinical early-warning forecasts.
