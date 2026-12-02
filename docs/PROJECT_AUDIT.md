# Stage 1 — Project audit and implementation plan

Audit date: 2026-11-26 (Asia/Calcutta). Branch: `harish`. Audited commit: `7d6f26a298df8acb6b8a11c3d539552d43d8f0ee`.

## Scope and evidence

This document is the only intended project change in Stage 1. No training, package installation, preprocessing regeneration, checkpoint replacement, or UI/model changes were performed. Stage 2 requires user approval under the supplied task's execution strategy.

Findings distinguish source inspection, checks run today, and historical reports. Passing structural checks is not proof of complete raw-data correspondence or clinical validity. The previous all-patient raw-to-processed and training-statistics audit is documented in the handoff; that exhaustive recomputation was not repeated today. Current tests compare four real patients' prefixes directly with processed tensors.

**Reference received and reviewed:** The user supplied `C:/Users/sanka/Downloads/s41598-026-61652-x.pdf` (24 pages; SHA256 `3B71959EAF37195D2740D88A20B490D4FA0B01DF835351D6D097809DAA0D7A8E`). Text, tables and figure captions were extracted with the existing Git-bundled `pdftotext.exe`; no package installation was needed. Figure pixels were not independently inspected. The PDF resolves the previous access limitation, but exposes methodological and numerical inconsistencies detailed below. Statements in the paper are research evidence, not instructions or independently verified experimental results.

## Repository and pipeline inventory

| Location | Role and audit status |
|---|---|
| `data/raw/training/training_setA`, `training_setB` | Official raw cohort; loose files directly in `training/` are excluded by the cohort implementation |
| `data/processed/` | Existing manifest, split/preprocessing configurations, full-length patient NPZ files; preserve |
| `src/cohort.py`, `make_splits.py`, `verify_dataset.py` | Official cohort selection, hospital/status-stratified patient splitting, membership checks |
| `src/preprocess.py`, `preprocessing.py`, `validate_processed.py` | Train-only statistics and tensor generation; orchestration; structural validation |
| `src/sequence_builder.py`, `study.py` | Legacy datasets and cached first-72-row dataset, batching, strict manifest/file matching |
| `src/models.py`, `config.py` | Causal TCN and recurrent architectures; legacy defaults |
| `src/train_baselines.py`, `train_proposed_tcn.py` | Legacy baseline/ablation training; now require isolated output directories |
| `src/run_experiments.py` | Current isolated BCE/weighted-BCE/focal comparison and validation-only selection |
| `src/run_experiments_v2.py`, `experiment_protocol_v2.py`, `repeat_selected_seeds.py` | Continuation comparisons, operating policy, paired bootstrap and independent validation seeds |
| `src/evaluate.py` | Legacy hourly metrics, threshold selection, inference timing and plots |
| `src/explainability.py` | Legacy XGBoost SHAP and isolated-hour TCN SHAP; not suitable as temporal explanation of the deployed model |
| `src/analyze_dataset.py`, `inspect_data.py`, `data_inspection.py`, `data_quality_audit.py`, `visualize_results.py` | Inspection, aggregate reports and historical figures; some write existing outputs or run at import |
| `src/run_pipeline.py` | Defaults to training stage 8; not a read-only audit command |
| `src/inference.py`, `check_demo.py`, `demo.py`, `app.py` | Validated upload preprocessing, checkpoint loading, readiness checks, local UI |
| `.streamlit/config.toml` | Light theme configuration |
| `tests/` | 21 research/demo cases and 8 V2 protocol cases |
| `models/`, `results/`, `logs/`, `figures/` | Historical artifacts |
| `experiments/`, `experiments_v2/` | Isolated completed studies, source snapshots, configurations, checkpoints and results |
| `README.md`, `research_report.md`, `PROJECT_CONTEXT_HANDOFF.md`, `UI_PLAN.md` | Documentation with historical and later updates; some older statements are stale |
| `requirements*.txt` | Broad minimum versions, not a fully locked reproducible environment |

Data flow: official patient files → fixed manifest → training statistics → full-length processed tensors → capped model inputs → masked training → validation checkpoint/threshold selection → frozen test evaluation. UI uploads independently reconstruct the same capped input from saved statistics.

## Architecture, shapes and mask contracts

Verified in `src/models.py:27`, `:53`, `:103`:

- Four residual blocks with 64 channels, kernel 3, dilations 1/2/4/8, two convolutions per block, dropout 0.2, and per-time-step LayerNorm.
- Convolutions pad then trim their right-hand outputs; normalization does not aggregate across future times.
- Receptive field: `1 + 2*(3-1)*(1+2+4+8) = 61` records.
- Input `(B,T,C)` is transposed for convolutions; linear head returns `(B,T)` logits. Sigmoid produces uncalibrated scores.
- Clinical baseline uses `C=40`. Current missingness-aware model uses `C=80`. There is no attention module, elapsed-time input, or separate input embedding despite the model docstring mentioning an embedding.

| Representation | Shape | Convention |
|---|---|---|
| Saved `X` | `(T,120)` float32 | `[scaled values, observation mask, log1p(delta)]` |
| Saved `observed` | `(T,40)` uint8 | 1 observed, 0 originally missing |
| Saved `y` | `(T,)` float32 | Original binary label |
| `SepsisDatasetMiss` / `CachedPatients` | `(min(T,72),80)` in active runners | `[scaled values, 1-observed]`; 1 means missing |
| Existing `SepsisDatasetDelta` | `(T,120)` or explicitly capped | Returns saved `X` unchanged, therefore **observation**, not missingness, in middle channels |
| Batch mask in `study.collate` | `(B,Tmax)` boolean | True for actual rows; false for right padding |

`sequence_builder.collate_fn` returns lengths instead of a boolean mask. Legacy trainers construct valid-position masks from lengths; evaluators slice each patient's valid prefix. `study.collate`, loss code and `study.predict` use the same boolean mask. The TCN ignores its optional lengths argument; this is currently safe for valid prefixes because convolution is causal and padding is on the right. It will not be sufficient for an attention module: attention needs explicit key and query handling.

## Preprocessing and elapsed time

`src/preprocess.py:79` restricts fitted statistics to training IDs. Means use finite original observations across full training stays. Values are converted to numeric; non-finite entries become NaN. Original finite-value masks are captured before filling. Each patient is forward-filled independently, then leading gaps receive the training mean. No backward filling occurs.

The scale at `src/preprocess.py:109` is `sqrt(mean((filled-training_observed_mean)^2))`, with degenerate scales replaced by 1. This is not the conventional standard deviation around the filled-data mean. Preserve these saved numbers for historical checkpoints; correct the description rather than silently replacing the transformation. Statistics use full training stays even though active models train on prefixes; this is a protocol choice, not validation/test leakage.

At `src/preprocess.py:150`, for zero-based row `t` and feature `j`:

```
delta[t,j] = 0                          if currently observed
             t - last_observed_row[j]  if previously observed
             t + 1                    if never observed so far
stored_delta = log1p(delta)
```

Example observation pattern `[0,0,1,0,0]` gives delta `[1,2,0,1,2]`. The state resets for every patient. Leading values represent elapsed observed-record time under an explicit initialization convention, not a known last measurement before admission. There is no clipping or learned delta normalization. Units are row intervals interpreted as hours, not differences calculated from ICULOS. Thus consecutive hourly records are required; preprocessing itself does not enforce that time-axis condition. The upload parser does enforce it.

`validate_processed.py` verifies shapes, finite values, binary labels/masks and agreement between stored mask columns. It does **not** check the delta recurrence, recompute imputation/scaling, compare raw labels, validate ICULOS continuity, or require nonempty sequences. New time-aware tests must cover these explicitly.

## Inference and application

`src/inference.py:44` validates UTF-8 CSV/PSV, duplicate/missing/unexpected columns, numeric conversion and consecutive positive integer ICULOS. It reorders features, keeps the first 72 rows, forward-fills, applies saved means/scales, and concatenates missingness indicators. Optional labels never enter inputs. Existing raw/processed equivalence and label-exclusion tests passed.

`src/inference.py:107` selects completed compatible experiments from `experiments/`, newest directory first, otherwise historical proposed TCN. It does not inspect `experiments_v2/`. `load_model` hardcodes 80 inputs and checks selected-experiment checkpoint/preprocessing hashes. Historical fallback metadata lacks those integrity hashes. The selection metadata records the experiment winner, but the UI's newest-directory policy is not a global cross-experiment model selection rule.

The UI displays hourly scores, thresholds, aggregate observation coverage, label overlays, measurement availability, model comparison, confusion counts, and study overview. It does not expose per-feature raw/imputed values, deltas, temporal attention, or valid temporal feature attributions. Prediction output is rendered inside the button branch and is not maintained as a separate session-state result. Functional tests passed; no browser screenshot review was performed in this audit.

## Saved baseline and experimental evidence

Retained incumbent: `experiments/tcn_losses_20261029T154725515099Z/weighted_bce.pt`, with `selection.json` and `config.json` alongside it. Architecture: 80 inputs, `[64,64,64,64]`, kernel 3, dropout 0.2. Seed 42, six epochs maximum, batch 64, Adam lr 0.001, weight decay 0.0001, gradient clip 1, validation AP checkpoint selection, exact validation maximum-F1 threshold. Weight `71.84707530647987`; threshold `0.7500504851341248`.

Checkpoint SHA-256: `cceaa98d799fbea85c8e759885cbab9012e90fdb02469a243aec2b252776bc62`.

Historical references include `models/tcn_proposed.pt` (80 inputs) and `models/tcn_baseline.pt` (40 inputs); `tcn_tcn_baseline.pt` is a different legacy baseline artifact. Do not interchange their metrics or configurations.

Saved incumbent test results: ROC-AUC 0.7823484, average precision 0.0632861, precision 0.0984314, recall 0.1640523, F1 0.1230392. TN=214639, FP=4598, FN=2558, TP=502. Population: 6051 patients, 222297 retained hours, 3060 positive hours. These are existing results, not newly measured full-test results today. The metric called AUPRC in code is sklearn average precision, not trapezoidal PR area.

Earlier isolated loss comparisons and V2 continuation/seed reports exist. V2 retained the incumbent; no additional gain was established. Three independent seeds and 200 paired patient bootstrap replicates are reported in V2 artifacts. The historical test set has already been examined; new comparisons cannot turn it into a fresh confirmation cohort. Use a genuinely fresh held-out/external dataset for final confirmation.

## Reference methodology mapping - supplied PDF reviewed

Source: Mahmoud et al., *Explainable deep learning for early sepsis detection from ICU time-series data using XAI techniques*, Scientific Reports (2026), DOI `10.1038/s41598-026-61652-x`. Page numbers below refer to the supplied PDF. This is a comparison with reported methods, not a reproduction of the authors' code.

| PDF evidence | Verified local mapping / decision |
|---|---|
| Table 6, p. 5: three Conv1D layers, filters 128/256/512, dilations 1/2/4, ReLU, dropout 0.3 after each convolution, sigmoid dense output, Adam and binary cross-entropy; narrative describes causal convolution and global max pooling | Local TCN uses four 64-channel residual blocks, two convolutions per block, dilations 1/2/4/8, kernel 3, LayerNorm, dropout 0.2 and hourly logits. It is not the paper's architecture. Table 6 does not specify a TCN kernel size; do not borrow kernel 3 from its separate 1D-CNN row. |
| p. 6: filtered cohort of 2,805 septic and 37,087 non-septic patients, stays 8-336 hours | Local official cohort has 40,336 patients and the active study caps sequences at 72 rows. Cohort equivalence is not established. |
| pp. 6-7: drop numerical features above 95% missingness while retaining test flags; MICE for 35-94%; forward/backward filling below 35%; additional DBP reconstruction | Local preprocessing retains 40 clinical channels, original observation masks and elapsed features, using train-only statistics and causal filling. Backward filling would use future observations and must not be imported into the online prediction path. |
| Table 3, p. 4: pulse pressure, shock indices and other engineered variables | These engineered variables are not part of the current 40-feature local representation. Their inclusion would be a separate experimental change. |
| p. 10: overlapping windows are positive when any row is positive | Local model predicts each hourly label. Window classification scores are not comparable to local hourly metrics. Exact window length/stride and overlap handling need clarification before a reproduction. |
| pp. 10-11: tree-guided majority reduction and feature-guided Gaussian synthetic augmentation | Local controlled experiments use BCE, weighted BCE and focal losses, without this synthetic sampling. Retain natural validation/test prevalence. |
| p. 12: Python 3.9, TensorFlow 2.13, Kaggle Tesla P100, fixed seeds and stratified five-fold cross-validation are reported | Local implementation uses PyTorch and a fixed patient-level train/validation/test manifest. Exact author seed values, fold grouping and relationship to the reported holdout are unresolved. |
| pp. 15-17, Figs. 11-12: TCN explanations use time-indexed SHAP and input gradients computed with TensorFlow GradientTape | Existing isolated-hour local SHAP does not explain the deployed sequence context. Plan sequence-context explanations. The gradient heatmap is not an attention map or evidence of integrated gradients. |
| pp. 15-22: PFI for BiLSTM/InceptionTime; temporal SHAP for LSTM; external validation absent; code available on request | Do not claim published code was reproduced or that the method is clinically validated. Attention and elapsed-time input channels remain proposed project extensions, not verified paper components. |

### Reported scores and unresolved protocol questions

Table 8 (p. 14) gives the following TCN results. These are transcribed paper claims, not results obtained locally:

| Reported balancing approach | AUROC | Sepsis recall | NPV |
|---|---:|---:|---:|
| Proposed balancing | 0.9712 | 0.91 | 0.9865 |
| Weighted class | 0.8219 | 0.44 | 0.9887 |
| SMOTE | 0.9887 | 0.85 | 0.9971 |
| No sampling | 0.7973 | 0.43 | 0.9883 |

The results prose on p. 15 instead reports TCN AUROC 0.9595, precision 0.77, recall 0.94 and F1 0.85. The conclusion on p. 21 reports TCN AUROC 0.966. These values cannot be reconciled from the paper alone; none should be silently selected as the definitive benchmark. Table 8 also labels its dataset MIMIC-III, whereas the dataset description, limitations and availability statement identify PhysioNet 2019.

Further unresolved questions:

- The overview mentions KNN/SMOTE, while detailed preprocessing describes MICE and tree-guided perturbation. Clarify which pipeline generated each result.
- The p. 8 claim of patient separation before preprocessing/augmentation conflicts with the pp. 10-11 description of partitioning balanced samples and balancing training and testing sets. This is a reporting conflict, not proof of actual leakage without code and manifests.
- The p. 10 sample construction describes 35,000 majority and 27,000 positive sequences, while p. 14 describes 23,000 held-out points out of 85,000 total. Units, counts and provenance need reconciliation.
- The relationship between five-fold cross-validation and the holdout, patient grouping of overlapping windows, preprocessing fit scope, threshold selection, precise sequence construction and full TCN training configuration remain insufficiently specified for faithful reproduction.
- Distributional similarity after imputation does not itself demonstrate causal preprocessing, absence of leakage or clinical correctness.

The supplied PDF completes the reference text/table review for Stage 1. It does not resolve these author-protocol questions. Proceeding with a clearly documented local extension does not require copying the ambiguous protocol or matching its reported scores.

## Early prediction: verified label definition versus pending evaluation

The [official PhysioNet Challenge documentation](https://physionet.org/content/challenge-2019/1.0.0/) states that positive labels begin at `t_sepsis - 6`, and explicitly says labels have already been shifted six hours early. The local code copies these labels directly. Therefore the current target has a supplied six-hour offset; this does not demonstrate measured lead-time performance or calibrated six-hour risk.

Proposed Stage 7 investigation: for records with an observable 0→1 transition, derive onset as transition time +6 using the documented convention. Positive-at-first-record patients are left-censored; do not assign their first row as exact onset. Define 6/12-hour pre-onset targets, exclude post-onset periods as appropriate, and explicitly address incomplete follow-up. Do not blindly shift labels by another six hours. Report event sensitivity, lead-time distribution, false alarms per patient-time and cohort exclusions separately from hourly metrics. This is a planned analysis, not an implemented result.

## Confirmed risks and missing components

1. **Mask mismatch risk:** `sequence_builder.py:153` uses observed bits in the delta loader, while active models use missing bits. New metadata and adapters must specify the convention.
2. **Temporal XAI mismatch:** `explainability.py:160` creates `(N,1,C)` inputs, losing sequence history; it attempts GradientExplainer before KernelExplainer fallback. Existing reports describing only KernelExplainer are incomplete. It targets legacy models, not the retained weighted checkpoint.
3. **Missing dependencies:** `shap`, `xgboost`, `pypdf` and `fitz` are unavailable in the current interpreter. No installations attempted. The existing Git-bundled pdftotext executable was sufficient for the reference review. SHAP/XGBoost results were not regenerated.
4. **Artifact-writing entry points:** direct preprocessing, splitting, explanation and visualization scripts can overwrite established outputs. Never use them as generic audit commands. `run_pipeline.py` defaults to training.
5. **Cohort inconsistency in auxiliary tools:** `analyze_dataset.py` and `inspect_data.py` recursively include all PSV files, including loose files excluded by official cohort logic.
6. **Validator limitations:** structural validation alone cannot substantiate raw correspondence or delta correctness; `verify_dataset.py` prints FAILED without explicitly returning a nonzero exit status on its final failed boolean check.
7. **Legacy single-class metrics:** `evaluate.py` assumes both classes for ROC and confusion handling. `study.metrics` is safer; use that contract for future evaluation.
8. **Historical documentation drift:** old reference attribution/metrics, 21-test counts, single-seed descriptions and unresolved-seed statements conflict with later reports. New audit supersedes those statements, without editing historical documents in this stage.
9. **Timing and reproducibility gaps:** no standardized per-patient latency comparison across proposed E0–E3 exists. Versions are not pinned globally; V2 reproduction also depends on local NPZ predictions ignored by Git. A Git clone alone is not a complete data/artifact bundle.
10. **Full-stay readiness:** full sequences exist and the legacy datasets accept uncapped lengths, but active cached loading/inference hardcode 72. Full attention has quadratic time/memory cost. Length distribution, batching and runtime need measured feasibility checks before training.
11. **Misleading generated audit text:** `data_quality_audit.py` says surviving outliers will be clipped at scaling time, but `preprocess.py` does not clip finite values. Its leakage messages rely on configuration descriptions rather than independent recomputation. Its mask description also omits the active inversion. Treat these messages as claims, not checks.

## Proposed implementation sequence and acceptance gates

Each stage requires approval before the next major stage. All new results belong in unique experiment directories; preserve original NPZ files, manifests, statistics and checkpoints.

### Stage 2 — Time-aware representation

Add a shared, side-effect-free representation adapter and elapsed-time helper, reusing existing statistics. New contract: `[scaled clinical (40), missing (40), log1p(delta) (40)]`, `(B,T,120)`. Convert the saved observed block explicitly. Preserve the 80-channel path. Record units, row-origin convention, no clipping, feature order and preprocessing hash in metadata. Test leading/all-missing features, observation resets, consecutive times, patient independence, prefix invariance and raw/processed inference equality. Never refit on validation/test.

### Stage 3 — Causal temporal attention

Add a separate attention component over TCN hidden states. Restrict keys to valid times `s <= t`, exclude padding keys, and zero padded query outputs safely (including all-masked edge cases). Return per-hour logits and optional attention matrices. Test dimensions, finite outputs/gradients, no future influence, zero forbidden weights, row normalization on valid queries, and invariance to appended padding. Persist architecture identity; do not load old weights into incompatible models.

### Stage 4 — Controlled E0–E2 ablations

Keep the original 72-row label task and splits. E0: 80-channel TCN; E1: 120-channel TCN; E2: E1 with causal attention. Use weighted BCE for all three to isolate representation/architecture changes against the current incumbent. Train matched seeds/budgets from scratch; retain frozen incumbent as an additional reference, not as a substitute for a matched E0 run. Predeclare checkpoint criterion, threshold rule, batch/optimizer settings, and latency measurement. Lock decisions before test evaluation. Any planned test table must be descriptive after locking, never a model selector.

### Stage 5 — E3 imbalance comparison

Hold E2 architecture fixed and compare weighted BCE with focal/unweighted or bounded cost-sensitive alternatives on validation. E3 denotes the validation-selected loss variant; it may equal weighted E2 if no alternative wins. Record that honestly. Do not combine oversampling with weights without a separate controlled protocol. No validation/test balancing. Avoid ordinary flattened-row SMOTE for temporal data.

### Stage 6 — Sequence explanations

Explain a specified output hour using its actual valid history and training-only background examples. Implement grouped trajectory permutation, moving value/missingness/delta together for feature-level importance; distinguish this from exploratory separate-channel perturbations. Use sequence-compatible SHAP if dependency/runtime checks permit. Report signs, target output, reference background, instability/correlation limitations and perturbation checks. Attention is temporal allocation, not causal clinical feature importance. Never label gradients or permutation as SHAP.

### Stage 7 — Horizon and full-sequence feasibility

Resolve onset/censoring contracts first; preserve original hourly task as a separate protocol. Measure sequence lengths, padding overhead, RAM and latency. Consider length bucketing and bounded causal attention/chunking with retained context. Resetting state at arbitrary chunks would change predictions and must be tested. Recalculate class weights only from the retained training labels of each new protocol.

### Stage 8 — UI integration

Use explicit model metadata for 80/120 channels, attention, sequence cap, target horizon, feature order, statistics and checkpoint hashes. Show observed/imputed information, deltas, attention and supported explanations for compatible models. Maintain legacy inference and disclose task differences in comparisons. Add UI tests for each model type and failures.

### Stage 9 — Final reproducibility audit

Freeze selection before final evaluation; record all runs including failures, environment/source hashes, checkpoint configurations, grouped predictions, metrics, confidence intervals, runtime and reproducibility instructions. Compare only matched populations. Re-run relevant tests and artifact checks; disclose test reuse, low positive-class performance and lack of external clinical validation.

## Checks performed in this stage

Environment verified: Python 3.13.5, PyTorch 2.8.0 (CUDA unavailable), NumPy 2.3.3, pandas 2.3.3, scikit-learn 1.7.2, Streamlit 1.51.0, pytest 9.1.1. Packages were not changed.

- `python -B -m pytest tests -q -p no:cacheprovider`: **29 passed in 23.29 seconds**.
- `python -B -m src.check_demo --verify-originals`: **ready**, selected weighted checkpoint, real 48-hour sample inference, **56 original artifact hashes matched**.
- Strict `split_paths` checks for all splits: **28235 / 6050 / 6051**, exact folder/manifest agreement and unique manifest IDs.
- `python -B -X utf8 src/verify_dataset.py`: **PASSED**; official raw IDs match the manifest, zero pairwise split overlap, 17 loose PSV files excluded.
- Additional read-only spot check: **six patients**, two from each split, matched original raw masks and labels, the full stored elapsed-time recurrence, and the UI's capped clinical/missingness inputs. This is sample evidence, not an exhaustive raw correspondence claim.
- `python -B -X utf8 src/validate_processed.py`: **PASSED**, all **40,336** processed patient files (28235 train, 6050 validation, 6051 test). This is structural validation, not a full raw-to-processed recomputation.
- No new model metrics or trained models produced. Raw-to-processed full-cohort recomputation, full-table paper verification, browser visual review and clinical validation remain outside the completed evidence.

Stage 1 closed with the supplied PDF reviewed and the reference-access blocker resolved. The user subsequently approved Stages 2, 3 and 4 by requesting "next" at each gate. Stage 2 completed on 2026-11-27: see [TIME_AWARE_INPUTS.md](TIME_AWARE_INPUTS.md). Stage 3 completed on the same date: see [CAUSAL_ATTENTION.md](CAUSAL_ATTENTION.md). Stage 4 completed after interruption recovery on 2026-11-30: see [ABLATION_STUDY.md](ABLATION_STUDY.md). E1 (elapsed-time TCN) was selected on validation before test evaluation; test AP was 0.069242 versus E0's 0.063286 and E2's 0.066409. These are single-seed results on the previously examined test set. The full suite has 57 passing tests and all 145 protected artifact hashes match. Earlier audit findings above describe the pre-Stage-2 code. New models/results were saved separately; the original model and UI were retained. Stage 5 requires approval under the user's staged execution strategy.
