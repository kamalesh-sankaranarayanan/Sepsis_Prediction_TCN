# Journal enhancement report

**Status:** Completed. All three screening runs, retained-checkpoint evaluations, paired statistical analysis, validation selection lock, exploratory historical test evaluation, inference checks, regression suite and publication artifacts are complete.

## 1. Original project and repository safety

The project is an hourly, causal temporal-convolutional-network research prototype trained on the PhysioNet/CinC 2019 cohort. The authoritative baseline is `13fefe4a67dfbefea0096bd7bb216c55b053f9cb`, the fetched `origin/harish` commit. The original local checkout was clean at `43a2e7d2f2eec4375d1bb1672ee60093a11293e0`. Both versions remain recoverable.

| Item | Location / value |
|---|---|
| Original checkout | `D:\Final Year Project\Sepsis_Prediction_TCN` |
| Isolated clone | `C:\Users\haris\Documents\ChatGPT\Final Year Project\journal-enhancements` |
| Development branch | `journal-enhancements` |
| Backup refs | `backup/pre-journal-enhancements`, `backup/pre-local-harish`, `v1.0-pre-journal` |
| Original Git bundle | `../pre-journal-backup.bundle`, complete history verified |
| Ignored processed-cache backup | `../pre-journal-processed-cache.zip`, 40,336 patient records + three metadata files, all CRC checks passed |
| Git bundle SHA-256 | `98e929d13049b05b481e6cda01b6b5853445d443059d6771d40294ff054b4344` |
| Cache archive SHA-256 | `29961965a9b957e883fc7c956153085ff4e684699638fd6eb2aff63d29afbecb` |
| Enhanced artifact backup | `../journal-enhancements-results.zip`, 106 files, 25,968,636 bytes, all CRC checks passed |
| Enhanced artifact SHA-256 | `5389d5955b2ed0617087f277a5a6f10b520f5038b45b2a37de6a3df04368e037` |
| Enhanced Git snapshot | `../journal-enhancements-final.bundle` |

Recovery example (from the isolated clone's parent directory, using a fresh destination only):

```powershell
git clone --branch backup/pre-journal-enhancements .\pre-journal-backup.bundle recovered-baseline
Expand-Archive -Path .\pre-journal-processed-cache.zip -DestinationPath recovered-baseline\data\processed -Force
```

An independent recovery clone from the bundle reproduced both original commit hashes; `git fsck --no-reflogs` returned exit code 0. The local `harish` checkout and GitHub remote are untouched. The dataset is reused read-only. The original raw data remain in the original data library.

To restore the enhanced code and its local result/checkpoint artifacts into a new sibling directory, use the final bundle and result archive from their parent directory:

```powershell
git clone --branch journal-enhancements .\journal-enhancements-final.bundle recovered-journal
Expand-Archive -Path .\journal-enhancements-results.zip -DestinationPath recovered-journal -Force
```

## 2. Original results verified against actual artifacts

Common validation population: 6,050 patients, 223,640 hours, 3,029 positive hourly labels. Checkpoint hashes and validation thresholds were retained. All seven TCN AP scores reproduced from regenerated predictions. The linear SGD AP was confirmed from the saved aggregate artifact; its fitted model was unavailable in the tracked repository.

| Model | Validation AP | AUROC | F1 |
|---|---:|---:|---:|
| Linear logistic SGD (saved aggregate) | 0.02354 | 0.69912 | 0.04780 |
| E0 weighted BCE | 0.06427 | 0.78892 | 0.13017 |
| E1 weighted BCE | 0.06920 | 0.80072 | 0.13682 |
| E2 attention weighted BCE | 0.06875 | 0.77959 | 0.13302 |
| E1 BCE, six epochs (seed 42) | 0.06954 | 0.80339 | 0.13527 |
| E1 BCE, 20-epoch cap (seed 42) | 0.07072 | 0.79901 | 0.13789 |
| E1 BCE, 20-epoch cap (seed 43) | 0.07371 | 0.80543 | 0.13714 |
| E1 BCE, 20-epoch cap (seed 44) | 0.06727 | 0.79899 | 0.12635 |

For frozen seed 43, ranking metrics match the saved artifacts while one positive row falls just below the identical fixed threshold in the current CPU environment. The saved F1 was 0.13731; reproduced F1 is 0.13714. This small cross-environment threshold difference is disclosed, and no threshold was re-optimized.

## 3. Dataset and evaluation protocol

- Patient splits: train 28,235, validation 6,050, historical test 6,051, stratified by source and full-stay positive status. No patient-ID overlap.
- Inputs: causal forward-fill and training-mean leading-gap imputation; training-only means/scales, original missingness, time since last measurement. Model-specific channels: E0=80, E1=120, E2=120 plus attention.
- First 72 rows; prediction target is the original hourly label. Padding is masked. Validation AP controls checkpoint selection, validation F1 fixes thresholds. `auprc` in artifacts is sklearn AP, not trapezoidal PR-AUC.
- Dataset labels start six hours before the challenge's defined sepsis onset. Clinical onset was not independently adjudicated.

See [JOURNAL_PROTOCOL.md](docs/JOURNAL_PROTOCOL.md) for the complete reference audit, equations, exact warning definitions, model configurations and statistical methodology.

## 4. Completed and pending enhancements

| Enhancement | Status |
|---|---|
| Patient-level warning and alarm evaluation | Complete, seven retained checkpoints |
| Patient-bootstrap confidence and paired intervals | Complete for retained checkpoints, 1,000 draws each |
| Clinical feature ablation | Completed, including a matched fresh E1 comparator |
| Reference-inspired adaptation | Completed all 20 epochs, best epoch 19, causality and inference checks passed |
| Dashboard and full regression | 89 passed, zero skipped with project-required Streamlit 1.51 and temporary dataset test fixtures |
| Independent external validation | Unavailable; no new external cohort acquired |

Additional clinical or reference-model seeds were deferred because neither screening candidate improved the primary validation AP against the same-environment E1 comparator. The existing three E1 seeds remain the training-variability evidence. The negative screening results, checkpoints and histories are retained.

## 5. Clinical feature screening

Optional 130-channel E1 appends shock index, modified shock index, pulse pressure, BUN/creatinine and SpO2/FiO2, plus one validity indicator per relationship. Both component measurements must be observed in the same row. Valid training-row counts are 884,913; 906,390; 709,721; 63,214; 81,411 respectively. Additional normalization statistics are fitted only from these valid training rows and saved separately.

| Same-config seed 43 checkpoint | AP | AUROC | Precision | Recall | F1 | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| Historical E1 | 0.07371 | 0.80543 | 0.09445 | 0.25025 | 0.13714 | 118,401 |
| Fresh matched E1 | 0.07631 | 0.80424 | 0.10503 | 0.21162 | 0.14039 | 118,401 |
| Clinical E1 | 0.07294 | 0.80338 | 0.10696 | 0.21459 | 0.14276 | 120,961 |

Clinical AP is 0.003369 lower than fresh matched E1 (approximately 4.42% relative decrease), while F1 is 0.00238 higher. The clinical relationship extension increases measured threshold F1 slightly while reducing ranking AP. The fresh matched E1 AP is 0.002601 higher than the historical E1 seed-43 checkpoint (3.53% relative increase), under the same architecture, seed and nominal training configuration but a different software environment. This is a newly measured checkpoint result, with attribution and statistical uncertainty considered separately.

## 6. Reference-inspired architecture

The supplied Scientific Reports article (DOI [10.1038/s41598-026-61652-x](https://doi.org/10.1038/s41598-026-61652-x), Table 6) specifies three convolution layers, 128/256/512 filters, 1/2/4 dilation, ReLU, dropout .3, global max pooling, a sigmoid head, Adam and BCE. TCN kernel width is unspecified. Our adaptation chooses kernel 3, preserves the causal layers, and uses a cumulative max and shared hourly head so each output is causal. It shares the 120-channel E1 representation and hourly evaluation population.

The reference-inspired adaptation completed 20 epochs and selected epoch 19. Its AP was 0.05862, AUROC 0.79465, precision 0.08610, recall 0.20832, F1 0.12184 and accuracy 0.95933. It contains 539,009 parameters (compared with E1's 118,401), with substantially higher measured fit and inference costs. Its AP is lower than fresh matched E1 by 0.01769 (approximately 23.19% relative decrease). This result describes the causal adaptation on our common task; published window-level metrics cannot be compared directly with our hourly AP.

## 7. Patient-level warning metrics

| Model | Patient sensitivity | Patient specificity | Valid warnings / eligible | Alert episode precision | False alarms/day | Lead median (IQR), h | Prefix utility |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | .4373 | .8756 | 27/262 | .0220 | .1379 | 3 (1.5–5.5) | .1394 |
| E1 weighted | .4801 | .8840 | 30/262 | .0248 | .1414 | 3 (2–5.75) | .1590 |
| E2 | .5352 | .8634 | 35/262 | .0247 | .1572 | 2 (1–5) | .1863 |
| E1 BCE six epochs | .5749 | .8247 | 38/262 | .0197 | .1939 | 3 (1–4.75) | .1686 |
| Frozen E1 seed 43 | .6024 | .8405 | 48/262 | .0244 | .2271 | 4 (2–5) | .1821 |
| Fresh matched E1 seed 43 | .5046 | .8775 | 38/262 | .0272 | .1586 | 4 (2–5) | .1638 |
| Clinical E1 | .5382 | .8627 | 45/262 | .0305 | .1818 | 4 (2–5) | .1654 |
| Reference-inspired TCN | .3761 | .9165 | 26/262 | .0354 | .0689 | 3 (1.25–4.75) | .1491 |

Sensitive detection differs from timely warning. There are 327 positive-prefix patients, including 65 with first-row positives that do not have an observable label transition. A further 113 patients become positive after the first 72 rows. Valid warning coverage of all positive-prefix patients is 48/327 (14.68%) for frozen E1 and 45/327 (13.76%) for clinical E1. Lead times are before the first positive dataset label, conditional on a valid warning; no prospective clinical benefit has been established.

## 8. Statistical validation

Patient-resampling uncertainty is estimated with 1,000 paired cluster bootstrap samples (seed 20261225), retaining every valid hourly row of sampled patients and fixed thresholds. All original-model resamples are valid. Point AP and 95% interval:

| Model | AP | 95% CI |
|---|---:|---:|
| E0 | .06427 | [.05120, .08051] |
| E1 weighted | .06920 | [.05564, .08677] |
| E2 | .06875 | [.05486, .08728] |
| E1 six epochs | .06954 | [.05596, .08580] |
| E1 20 epochs, seed 43 | .07371 | [.05910, .09161] |
| Fresh E1 seed 43 | .07631 | [.06000, .09610] |
| Clinical E1 | .07294 | [.05888, .08986] |
| Reference-inspired TCN | .05862 | [.04803, .07309] |

Paired AP differences (1,000 valid draws for each):

| Candidate vs comparator | Difference | 95% paired interval | Interpretation |
|---|---:|---:|---|
| E1 vs E0 | +.00493 | [−.00306, .01350] | Descriptive improvement; interval includes zero |
| E2 vs E1 | −.00045 | [−.00710, .00741] | No AP gain established |
| Longer vs six-epoch BCE, seed 42 | +.00118 | [−.00440, .00793] | Interval includes zero |
| Longer seed 43 vs six-epoch seed 42 | +.00417 | [−.00323, .01317] | Training budget and seed differ |
| Fresh E1 vs historical E1, seed 43 | +.00260 | [−.00586, .01357] | Highest measured AP, but uncertain difference |
| Clinical vs fresh E1 | −.00337 | [−.01228, .00443] | Interval includes zero |
| Reference vs fresh E1 | −.01769 | [−.03250, −.00604] | Lower AP in this paired validation comparison |

Clinical E1 F1 difference versus fresh E1 is +.00238 (95% CI −.00691 to .01185). Its warning coverage difference is +.02672 (−.01181 to .06452) and false alarms/day difference +.02318 (.01485 to .03231). These fixed operating points show tradeoffs. Reference adaptation has lower warning coverage and patient sensitivity alongside a lower false episode burden. Fresh E1 versus historical seed 43 has lower patient sensitivity (difference −.09786, CI −.13982 to −.05714) and lower false alarms/day (−.06847, CI −.07863 to −.05875). Multiple comparisons were exploratory and intervals are unadjusted.

Three-seed longer-training AP is approximately `0.07057 ± 0.00322` (sample SD); this is training variability, separate from patient bootstrap uncertainty.

## 9. Validation selection and exploratory historical test

`journal_results/selection.json` froze the fresh 120-channel E1 configuration (seed 43, checkpoint epoch 11, threshold 0.0628713444) before loading the historical test evaluation cohort. Selection was based on validation results and the established E1 configuration. The same-environment seed-43 fresh E1 checkpoint is the recommended research model. The selected point AP is 0.07631, 95% patient bootstrap CI [0.06000, 0.09610], AUROC 0.80424 [0.78367, 0.82518], F1 0.14039 [0.11772, 0.16111]. Its validation patient sensitivity is 0.50459 [0.45209, 0.55987], specificity 0.87751 [0.86860, 0.88639], eligible warning coverage 0.14504 [0.10213, 0.19122], and false alarms/day 0.15861 [0.14567, 0.17263]. Warning coverage is 38/262 eligible and 38/327 total positive-prefix patients. The higher AP than prior E1 is a measured checkpoint result with inconclusive paired improvement evidence.

The historical test evaluation consists of 6,051 patients, 222,297 valid hours, 3,060 positive hours, 329 positive-prefix patients and 266 observed-transition patients. All five evaluation checkpoints and thresholds were locked on validation first. The historical test cohort has previously been examined in development, so the following outcomes are **exploratory**.

| Model | Historical test AP [95% CI] | AUROC | F1 | Sensitivity (patient) | Specificity (patient) | Valid warnings | False alarms/day |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 BCE six epochs | .06694 [.05390, .08560] | .79568 | .12168 | .55623 | .83153 | 56/266 | .18991 |
| Historical E1 seed 43 | .06765 [.05599, .08359] | .80213 | .12432 | .57143 | .84184 | 62/266 | .22176 |
| Fresh E1 (locked recommendation) | .06615 [.05506, .08247] | .80579 | .12697 | .48328 | .88378 | 51/266 | .15514 |
| Clinical E1 | .07108 [.05816, .08965] | .80004 | .13395 | .50760 | .86491 | 50/266 | .17458 |
| Reference-inspired TCN | .06263 [.05135, .07717] | .78176 | .12354 | .37082 | .92223 | 31/266 | .06456 |

Clinical E1's historical test AP is descriptively higher than the fresh baseline by .00493 (paired 95% CI −.00101 to .01293), despite its lower validation AP. The reference adaptation difference is −.00352 (−.01535 to .00756). The fresh E1's historical test AP is descriptively lower than historical E1 seed 43 by .00150; the corresponding paired interval for historical minus fresh is [−.00385, .00767]. All these historical paired AP intervals include zero. No model was promoted or threshold changed after this analysis; the reversal highlights the need for genuinely independent evaluation. Historical test confidence and paired tables report 1,000 valid resamples per AP comparison.

## 10. Costs and verification

- Clinical E1: 11 epochs, best epoch 8, 508.14 s total fit+validation, validation inference 1.34 s; no GPU.
- Fresh matched E1: 14 epochs, best epoch 11, 567.86 s total fit+validation, validation inference 1.58 s.
- Reference-inspired TCN: 20 epochs, best epoch 19, 3009.91 s total fit+validation, validation inference 22.68 s.
- Original checkpoint validation inference approximately 1.8–2.7 s per 6,050 patients in the current CPU environment; historical training and new inference timings must be labelled separately.
- Official normalized utility components independently agreed with the official scorer on 1,274 synthetic scenarios. Fresh E1, clinical and reference raw/cached/standalone inference concordance each checked 12 real validation patients, with zero maximum input discrepancy and maximum score discrepancies 4.47×10⁻⁸, 4.47×10⁻⁸ and 1.04×10⁻⁷, respectively. Clinical AP `0.07294378` vs trapezoidal PR-AUC `0.07269278` demonstrate the distinct definitions.
- Full regression with original Streamlit 1.45.1 showed 75 pass, 6 dashboard failures and 7 skips due to an API version mismatch. The declared Streamlit 1.51 dependency was installed only in a workspace overlay; reruns passed, and the final full suite passed 89/89 in 18.72 seconds after temporarily supplying nine small raw/processed fixture pairs for the seven real-patient tests. The temporary copies were removed. Original dashboard and data were unchanged.

## 11. Reproduction, limitations and conclusions

See [README.md](README.md) for commands and [JOURNAL_PROTOCOL.md](docs/JOURNAL_PROTOCOL.md) for reproducible definitions. Local artifacts are under `journal_results/`; aggregate manuscript tables and figures are in `journal_results/manuscript/`. All project changes are local to the isolated branch.

Supported claims: causal time-aware hourly prediction is reproducible, a patient-level warning evaluation and patient bootstrap provide richer retrospective evidence, and clinically derived features can be tested with a controlled pipeline. The existing E1 and longer-training gains are modest and seed-sensitive. Unsupported claims: independent test validation, a statistical AP superiority claim, clinical warning effectiveness, attention improving AP, clinical causation from explanations, or direct superiority to the window-level reference paper. The historical test set was already examined, and no external hospital cohort is available. The first-72 prefix limits event ascertainment and alert burden estimates.

Recommended manuscript framing: a reproducible missingness- and time-aware causal hourly TCN evaluated with patient-level risk and warning tradeoffs, paired uncertainty and transparent clinical/reference-inspired screening. The recommended research checkpoint is the fresh seed-43 E1 with 120 channels (epoch 11, validation F1 threshold 0.0628713444), retained in `journal_results/training/baseline/best.pt`. Its validation point AP is the highest measured; the previously examined test result and paired intervals support cautious, exploratory conclusions. The legacy dashboard selection remains separate from the journal research checkpoint and original application code is unchanged.

## 12. Manuscript artifact index

All files are under the isolated clone. Each figure is available as a vector PDF and 300-DPI PNG.

| Output | Path |
|---|---|
| Dataset characteristics | `journal_results/manuscript/dataset_characteristics.csv` |
| Model architecture and input table | `journal_results/manuscript/model_architectures.csv` |
| Existing E0/E1/E2 ablation | `journal_results/manuscript/ablation.csv` |
| Full validation model / clinical / reference comparison | `journal_results/manuscript/model_comparison.csv` and `.json` |
| AP absolute and relative changes | `journal_results/manuscript/ap_changes.csv` |
| Patient-level evaluation table and individual local artifacts | `journal_results/validation/`; new model results under `journal_results/training/` |
| Confidence and paired intervals | `journal_results/manuscript/confidence_intervals.csv`, `paired_comparisons.csv` |
| Seed consistency | `journal_results/manuscript/three_seed_consistency.csv`, `three_seed_summary.csv` |
| Computational cost | `journal_results/manuscript/computational_efficiency.csv` |
| Historical test exploratory tables | `journal_results/historical_test/` |
| Architecture diagram, ROC / PR, AP, CI and paired-effect plots | `journal_results/manuscript/architecture_diagram.*`, `roc_curves.*`, `pr_curves.*`, `ap_comparison.*`, `ap_confidence_intervals.*`, `paired_ap_confidence_intervals.*` |
| Warning distribution, false-alarm burden | `journal_results/manuscript/warning_lead_time.*`, `false_alarm_burden.*` |
| Representative frozen E1 validation timeline and grouped training-donor feature sensitivity | `journal_results/manuscript/representative_timeline.*`, `representative_feature_sensitivity.*` |
| Manuscript supporting text | `docs/JOURNAL_MANUSCRIPT_TEXT.md` |
| Official utility and regression verification | `journal_results/utility_crosscheck.json`, `regression_summary.json` |
| Validation-only selection lock | `journal_results/selection.json` |

## 13. Actual development and experiment time

The three new screening runs used 4085.91 seconds (approximately 68.1 minutes) of recorded fit-plus-validation time. Actual total elapsed development, data loading, training, inference, bootstrap, backup, documentation and verification time was approximately 1 hour 35 minutes on 25 December 2026 (from initial 13:20 IST repository inspection to final consolidation around 14:55 IST). The development deadline was met well ahead of 26 December noon IST.
