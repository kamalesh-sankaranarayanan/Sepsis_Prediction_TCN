# Stage 3/4 novelty ablation results

These are the existing matched E0/E1/E2 runs, reused without retraining. They use the same patient-level split, first-72-hour validation cohort, seed 42, TCN blocks, optimizer schedule, and validation-only threshold selection. The historical test set was not used for this table.

| Experiment | Clinical values | Missingness | Elapsed time | Causal attention | Validation AP | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| E0 | Yes | Yes | No | No | 0.06427 | 0.78892 | 10.02% | 18.59% | 13.02% |
| E1 | Yes | Yes | Yes | No | **0.06920** | **0.80072** | **10.16%** | 20.96% | **13.68%** |
| E2 | Yes | Yes | Yes | Yes | 0.06875 | 0.77959 | 8.89% | **26.38%** | 13.30% |

## Evidence-based conclusions

- Missingness is present in both E0 and E1, so these runs do not isolate clinical values versus missingness alone. They establish the E0 missingness-aware baseline.
- Adding elapsed-time channels from E0 to E1 improves validation AP by **0.00493** and ROC-AUC by **0.01180**. It also raises F1 by **0.66 percentage points**. This is evidence supporting elapsed-time information under this protocol.
- Adding causal attention to E1 (E2) lowers validation AP by **0.00045** and ROC-AUC by **0.02113**, while increasing recall and lowering precision. Attention therefore does not demonstrate a ranking improvement in this matched run.
- The attention result should not be presented as a predictive improvement. Its temporal maps remain useful as model-sensitivity visualizations, subject to the report’s non-causal limitation.
- The separate historical test comparison shows the same direction: E1 test AP 0.06924 exceeded E0 0.06329, while E2 test AP 0.06641 was below E1. Because that test set was examined during development, these are descriptive historical results, not independent confirmation.

## Reproduction sources

- Validation table: `experiments_ablations/e0_e2_20261127T115540010630Z/recovered_validation_comparison.json`
- Test table: `experiments_ablations/e0_e2_20261127T115540010630Z/metrics_summary.csv`
- Architecture and representation definitions: `src/models.py`, `src/representation.py`, `src/attention.py`

No model was promoted or changed by this ablation report. The next high-value experiment is a properly matched sequence-length retraining study, followed by three-seed validation of the best length and loss configuration.
