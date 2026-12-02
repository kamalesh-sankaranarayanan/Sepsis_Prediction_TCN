# Final project report: Time-Aware Attention-Enhanced TCN

Completed experimental outputs: `final_20261130T055449279861Z`. This is a retrospective academic prototype, not a clinically validated diagnostic tool.

## 1. Problem statement
Study whether missingness, elapsed measurement time and causal temporal attention improve hourly sepsis-label classification, and separately evaluate first-label forecasting. Scores are uncalibrated model outputs, not diagnoses.

## 2. Dataset and preprocessing
PhysioNet 2019: 40,336 patient files; fixed patient splits 28,235/6,050/6,051. Training-only saved means/scales; within-patient forward fill and training-mean fallback. Original missingness is preserved. No splits, raw patient files or processed artifacts were regenerated. First 72 input rows are retained. The new cache checks stored ICULOS for observed consecutive hourly values over the full record; this is not a repeated exhaustive raw-to-processed audit.

## 3. Proposed architecture
Four 64-channel residual TCN blocks, two causal convolutions each, kernel 3, dilations 1/2/4/8, per-time LayerNorm and dropout 0.2. One hourly logit. Plain TCN receptive field is 61 rows. E0 consumes 80 channels, E1 consumes 120, E2 adds attention. The selected production-research checkpoint is E1 architecture with **bce**; complexity was not imposed when validation favored a simpler model.

## 4. Time-aware representation
Channels are 40 scaled clinical values, 40 indicators (1=originally missing), 40 log1p elapsed-hour values. Observations reset elapsed time to zero; missing rows increment it; leading missing rows count 1,2,3,... from record start. No future filling, elapsed clipping or extra normalization. Saved preprocessing hash binds inference to training statistics.

## 5. Causal temporal attention
E2 uses single-head scaled dot-product attention over TCN states, a residual addition and per-time LayerNorm. Future keys and padded keys/queries are excluded; fully masked rows remain finite. Weights describe allocation across temporal hidden states, not clinical feature effects or causation. The chosen E1 has no attention weights; the UI offers E2 separately rather than inventing them for E1.

## 6. Class imbalance
Compare BCE, weighted BCE and focal loss (positive alpha=0.75, gamma=2), without a hyperparameter search. Training-only retained-hour class weight is 71.847075. No validation/test oversampling. Weighted BCE seed42 was reused; BCE/focal alone were newly fitted on the same E1 architecture.

## 7. Experimental setup
Seed42 loss selection; seeds43/44 independent repeats. Batch64, Adam lr0.001, decay0.0001, gradient clip1, maximum6 epochs, validation-AP scheduler and patience2 early stopping. Highest validation AP selects checkpoint/loss; maximum validation F1 selects threshold, lowest threshold on ties. No test-based model or seed selection. PyTorch 2.8.0+cpu is CPU-only; CUDA unavailable. Source snapshots, configurations, checkpoints, predictions, preservation hashes and progress logs are included. Training times are not a fair hardware benchmark because host activity/interruption varied.

## 8. Architecture and loss comparisons
Completed matched-seed E0/E1/E2 test (ROC-AUC / AP / F1): E0 0.782348 / 0.063286 / 0.123039; E1 0.789215 / 0.069242 / 0.132052; E2 0.775894 / 0.066409 / 0.125212. E1 was selected on validation; E0 exactly reproduced the frozen incumbent. Full earlier study: `experiments_ablations/e0_e2_20261127T115540010630Z`. The interrupted E2 attempt and its completed restart remain preserved.

| Loss | Validation AP | Validation F1 | Epoch | Threshold | Reused |
| --- | --- | --- | --- | --- | --- |
| weighted_bce | 0.069200 | 0.136824 | 6 | 0.704579 | True |
| bce | 0.069542 | 0.135273 | 6 | 0.040946 | False |
| focal | 0.064422 | 0.136739 | 6 | 0.304075 | False |

Selected hourly test: ROC-AUC **0.795676**, AP **0.066944**, precision **0.086130**, recall **0.207190**, F1 **0.121677**. Confusion matrix [[TN,FP],[FN,TP]] = [[212510,6727],[2426,634]]. Threshold 0.040946096. 222,297 hours, 3,060 positive labels. Exact existing E1 test evaluation reused: False. Nonselected new losses were not evaluated on test.

Selection follows validation AP even when test ranking differs. In this completed loss comparison, BCE's narrow validation advantage over weighted BCE did not translate to higher test AP or F1 than the previously measured weighted-BCE E1 checkpoint. The weighted checkpoint remains preserved and available for comparison; the test set was not used to reverse the locked choice. Do not describe this loss-selection stage as a universal performance improvement.

## 9. Explainability
Global importance is AP decrease after jointly permuting each feature's clinical/missing/delta trajectory among same-length patients: 256 sampled held-out patients, 9600 valid hours, 84 positives, three permutations. 251 patients have non-singleton length groups. Negative importance is possible; variation and correlated features limit interpretation. No padded entries contribute to AP. Same-length grouping preserves delta recurrence but limits permutations.

| Feature | AP drop | Permutation SD |
| --- | --- | --- |
| Unit2 | 0.004863 | 0.001563 |
| EtCO2 | 0.004658 | 0.001058 |
| Unit1 | 0.004108 | 0.001012 |
| FiO2 | 0.003988 | 0.006095 |
| O2Sat | 0.001917 | 0.000478 |
| Fibrinogen | 0.001833 | 0.001372 |
| Chloride | 0.001702 | 0.001496 |
| Hgb | 0.001546 | 0.000666 |
| AST | 0.001259 | 0.000735 |
| PaCO2 | 0.001219 | 0.000824 |

Four deterministic test examples (two with positive labels, two without) have prefix-specific grouped training-donor score differences and separate E2 attention heatmaps. Donor is a real training patient with 72 rows. The perturbed donor history can be clinically implausible in combination with unchanged features; results are model sensitivity, not SHAP, treatment effects or clinical causation. Global and patient explanations answer different questions. See `explanations/` for plots, arrays, exact IDs and method settings.

The observed high rankings for care-unit indicators and sparsely measured features can reflect care context and measurement patterns, rather than a physiological cause of sepsis. Large permutation variability for some features further limits ranking certainty. This is a reason for external validation and context/shortcut investigation, not clinical endorsement of those features.

## 10. Early-warning evaluation
The [official label definition](https://physionet.org/content/challenge-2019/1.0.0/) sets labels positive six hours before clinical onset. These NEW tasks predict the **first positive label within the NEXT 6/12 hours**, only on pre-transition rows. They are not nominal 6/12-hour clinical-onset forecasts and do not guarantee that much warning. Inputs contain only current/past rows; full recorded future labels supply targets/follow-up, never inputs. Positive-first-row and non-monotone records are excluded. Negative targets require full horizon follow-up; post-transition rows are excluded. Separate horizon models were trained, selected and thresholded on corresponding training/validation targets. Hourly-label results remain a distinct baseline; cohort/prevalence differences prevent direct AP ranking across tasks.

| Horizon | Eligible train | Eligible val | Eligible test | auroc | auprc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6 | 27937 | 5985 | 5988 | 0.751498 | 0.035739 | 0.076698 | 0.069721 | 0.073043 |
| 12 | 27443 | 5873 | 5874 | 0.752534 | 0.078377 | 0.161644 | 0.127201 | 0.142369 |

Full exclusions, target counts and confusion matrices are in `horizon_results.json`. Exact-horizon event sensitivities and observed first-alert lead times are in `warning_metrics.json` and `tables/warning_metrics.csv`; these are first-label timings, not clinical onset timings. Right-censoring and the 72-row input limit constrain eligibility.

The `observed_transition` record category includes events beyond the retained input window. The `positive_patients` count includes only patients with at least one positive target in the scored prefix; those counts need not match. The 12-hour target also has a different prevalence and more censored controls than the 6-hour target.

| Horizon | Eligible event patients | Exact-horizon sensitivity | Window event sensitivity | Median alert lead hours |
| --- | --- | --- | --- | --- |
| 6 | 239 | 0.062762 | 0.108787 | 6.000000 |
| 12 | 195 | 0.133333 | 0.230769 | 12.000000 |

## 11. Multi-seed results
| Seed | auroc | auprc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.795676 | 0.066944 | 0.086130 | 0.207190 | 0.121677 |
| 43 | 0.795745 | 0.065749 | 0.084006 | 0.265359 | 0.127613 |
| 44 | 0.779853 | 0.065742 | 0.096759 | 0.200980 | 0.130629 |

| Metric | Mean | Sample SD |
| --- | --- | --- |
| auroc | 0.790424 | 0.009155 |
| auprc | 0.066145 | 0.000692 |
| precision | 0.088965 | 0.006833 |
| recall | 0.224510 | 0.035513 |
| f1 | 0.126640 | 0.004554 |

Sample SD uses ddof=1. Seed42 participated in loss selection, so this is conditional descriptive seed variability, not an unbiased external performance estimate. No best seed was chosen using test data, and no statistical significance is claimed.

## 12. Limitations and future work
The test set was previously examined during development. Need genuinely fresh held-out/external validation, calibration, uncertainty and subgroup assessment. Three seeds are limited. First72 rows exclude late input history. Early-warning tasks concern a shifted label proxy and have selection/censoring effects. Feature perturbations may be unrealistic and attention is not causal. No exhaustive hyperparameter search, clinical deployment validation or complete full-stay training was performed. Reference-paper window classification and internally inconsistent reported scores are not directly comparable to these hourly metrics; see the preserved project audit.

## 13. Conclusion
The work now includes a validated time-aware representation, causal attention implementation, controlled loss selection, practical explanations, separate future-label targets, three-seed evaluation and compatible original/new-model UI paths. The selected model and its numerical results above are empirical outputs; neither architecture complexity nor low classification error alone establishes clinical utility. Original models/results remain preserved.

## Reproduction and demo commands
Run from the repository root with the recorded environment and local dataset/artifacts present:

```text
python -B -m streamlit run app.py
python -B -m src.check_demo --verify-originals
python -B -m pytest -q -p no:cacheprovider
python -B -m src.complete_study
python -B -m src.complete_study --resume RUN_DIRECTORY_NAME
python -B -m src.finalize_study RUN_DIRECTORY_NAME
```

`complete_study` starts a NEW timestamped study and reuses the fixed completed E1 baseline. Its explicit `--resume` mode reuses completed candidates and restores optimizer, scheduler and RNG state at durable epoch boundaries. An older partial fit lacking that state is preserved and restarted in a new attempt folder. Preserve failed directories and inspect status/progress before resuming. Recovery-state files are trusted local training artifacts, not arbitrary uploaded checkpoints. `finalize_study` verifies completed predictions and refuses to overwrite an existing final report. NPZ predictions/patient data are Git-ignored: transfer them separately for full artifact-level reproduction. The application performs local inference and does not save uploads. See `environment_versions.json`, `protocol.json`, `source/`, `final_source/`, `progress.jsonl`, and `verification.json`.
