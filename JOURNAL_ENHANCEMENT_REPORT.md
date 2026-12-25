# Journal enhancement report

**Status:** Evaluation, inference audit and clinical screening complete. Reference screening and same-environment baseline comparison are in progress. This report will be finalized after the experiments and validation lock.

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

Recovery example (from the isolated clone's parent directory, using a fresh destination only):

```powershell
git clone --branch backup/pre-journal-enhancements .\pre-journal-backup.bundle recovered-baseline
Expand-Archive -Path .\pre-journal-processed-cache.zip -DestinationPath recovered-baseline\data\processed -Force
```

An independent recovery clone from the bundle reproduced both original commit hashes; `git fsck --no-reflogs` returned exit code 0. The local `harish` checkout and GitHub remote are untouched. The dataset is reused read-only. The original raw data remain in the original data library.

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
| Clinical feature ablation | Clinical screening completed; matched environment comparison pending |
| Reference-inspired adaptation | Implemented, causality smoke checks passed, screening in progress |
| Dashboard regression | 81 passed, 7 skipped with project-required Streamlit 1.51 |
| Independent external validation | Unavailable; no new external cohort acquired |

## 5. Clinical feature screening

Optional 130-channel E1 appends shock index, modified shock index, pulse pressure, BUN/creatinine and SpO2/FiO2, plus one validity indicator per relationship. Both component measurements must be observed in the same row. Valid training-row counts are 884,913; 906,390; 709,721; 63,214; 81,411 respectively. Additional normalization statistics are fitted only from these valid training rows and saved separately.

| Same-config seed 43 checkpoint | AP | AUROC | Precision | Recall | F1 | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| Historical E1 | 0.07371 | 0.80543 | 0.09445 | 0.25025 | 0.13714 | 118,401 |
| Clinical E1 | 0.07294 | 0.80338 | 0.10696 | 0.21459 | 0.14276 | 120,961 |

Clinical AP is 0.000768 lower (approximately 1.04% relative decrease), while F1 is 0.00562 higher. This is a threshold/ranking tradeoff. A fresh E1 baseline in the same current environment is planned to improve attribution. No performance improvement is claimed from this single screening result.

## 6. Reference-inspired architecture

The supplied Scientific Reports article (DOI [10.1038/s41598-026-61652-x](https://doi.org/10.1038/s41598-026-61652-x), Table 6) specifies three convolution layers, 128/256/512 filters, 1/2/4 dilation, ReLU, dropout .3, global max pooling, a sigmoid head, Adam and BCE. TCN kernel width is unspecified. Our adaptation chooses kernel 3, preserves the causal layers, and uses a cumulative max and shared hourly head so each output is causal. It shares the 120-channel E1 representation and hourly evaluation population. Training still in progress at this interim stage. Paper window-level results cannot be directly compared with our hourly AP.

## 7. Patient-level warning metrics

| Model | Patient sensitivity | Patient specificity | Valid warnings / eligible | Alert episode precision | False alarms/day | Lead median (IQR), h | Prefix utility |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | .4373 | .8756 | 27/262 | .0220 | .1379 | 3 (1.5–5.5) | .1394 |
| E1 weighted | .4801 | .8840 | 30/262 | .0248 | .1414 | 3 (2–5.75) | .1590 |
| E2 | .5352 | .8634 | 35/262 | .0247 | .1572 | 2 (1–5) | .1863 |
| E1 BCE six epochs | .5749 | .8247 | 38/262 | .0197 | .1939 | 3 (1–4.75) | .1686 |
| Frozen E1 seed 43 | .6024 | .8405 | 48/262 | .0244 | .2271 | 4 (2–5) | .1821 |
| Clinical E1 | .5382 | .8627 | 45/262 | .0305 | .1818 | 4 (2–5) | .1654 |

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

Paired AP differences: E1–E0 `+.00493` CI `[-.00306, .01350]`; E2–E1 `-.00045` CI `[-.00710, .00741]`; same seed 42 longer–six epoch `+.00118` CI `[-.00440, .00793]`; seed-43 longer–seed-42 six epoch `+.00417` CI `[-.00323, .01317]` (seed also differs). All include zero. The E2–E1 AUROC difference is negative in the paired interval; attention's higher recall is therefore insufficient evidence of ranking improvement. All confidence and paired metrics are in the manuscript CSVs.

Three-seed longer-training AP is approximately `0.07057 ± 0.00322` (sample SD); this is training variability, separate from patient bootstrap uncertainty.

## 9. Costs and verification

- Clinical E1: 11 epochs, best epoch 8, 508.14 s total fit+validation, validation inference 1.34 s; no GPU.
- Original checkpoint validation inference approximately 1.8–2.7 s per 6,050 patients in the current CPU environment; historical training and new inference timings must be labelled separately.
- Official normalized utility components independently agreed with the official scorer on 1,274 synthetic scenarios. Clinical raw/cached/standalone inference concordance: 12 real validation patients, zero maximum input discrepancy and maximum score discrepancy 4.47×10⁻⁸. Clinical AP `0.07294378` vs trapezoidal PR-AUC `0.07269278` demonstrate the distinct definitions.
- Full regression with original Streamlit 1.45.1 showed 75 pass, 6 dashboard failures and 7 skips due to an API version mismatch. The declared Streamlit 1.51 dependency was installed only in a workspace overlay; rerun 81 passed, 7 skipped. Original dashboard code was unchanged. A final rerun is pending after remaining work.

## 10. Reproduction, limitations and conclusions

See [README.md](README.md) for commands and [JOURNAL_PROTOCOL.md](docs/JOURNAL_PROTOCOL.md) for reproducible definitions. Local artifacts are under `journal_results/`; aggregate manuscript tables and figures are in `journal_results/manuscript/`. All project changes are local to the isolated branch.

Supported claims: causal time-aware hourly prediction is reproducible, a patient-level warning evaluation and patient bootstrap provide richer retrospective evidence, and clinically derived features can be tested with a controlled pipeline. The existing E1 and longer-training gains are modest and seed-sensitive. Unsupported claims: independent test validation, a statistical AP superiority claim, clinical warning effectiveness, attention improving AP, clinical causation from explanations, or direct superiority to the window-level reference paper. The historical test set was already examined, and no external hospital cohort is available. The first-72 prefix limits event ascertainment and alert burden estimates.

Recommended manuscript framing: a reproducible missingness- and time-aware causal hourly TCN evaluated with patient-level risk and warning tradeoffs, paired uncertainty and transparent clinical/reference-inspired screening. Final model selection and total actual time will be recorded at the experiment freeze.
