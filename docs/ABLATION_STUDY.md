# Stage 4: controlled E0/E1/E2 ablation

Protocol fixed on 2026-11-27 before the run's test evaluation.

## Protocol

| Candidate | Inputs | Architecture | Loss |
|---|---|---|---|
| E0 | 40 clinical + 40 missingness | Existing causal TCN | Weighted BCE |
| E1 | E0 + 40 log elapsed-time channels | Existing causal TCN | Weighted BCE |
| E2 | E1 | Causal TCN plus temporal attention | Weighted BCE |

All candidates start from scratch with seed 42, use the same fixed patient manifest and first 72 rows, batch size 64, Adam learning rate 0.001, weight decay 0.0001, gradient clipping at 1, up to six epochs, and early stopping after two epochs without validation average-precision improvement. The learning-rate scheduler uses validation AP with patience 1 and factor 0.5. DataLoader generators reset to the same seed for identical patient ordering. Different architectures consume random draws differently; equal seeds do not imply equal parameters or dropout masks.

Class weight is computed from retained valid training hours only. Loss and metrics exclude padding. The shared 120-channel cache is checked for valid delta recurrence, and E0 sees exactly the first 80 channels. No statistics are refitted and no data are resampled. A frozen previous weighted-BCE incumbent is an additional reference; it does not substitute for E0.

For each candidate, choose the epoch with highest validation AP (earliest wins ties). Choose its threshold by maximum validation F1 (lowest threshold wins ties). Choose among E0/E1/E2 by validation AP, then validation F1, then stable candidate order. Persist an exclusive `selection_locked.json` before loading test data. Test metrics for all locked candidates are descriptive only. The frozen incumbent retains its original validation threshold. The UI model is not automatically switched by this experiment.

Inference timing uses the same first validation batch: three warmups, 20 measured CPU forward passes, median and 95th-percentile batch seconds. This excludes parsing, preprocessing and file IO, and is not an end-to-end clinical latency benchmark. Full test prediction time is recorded separately.

## Reproduction and artifacts

```text
python -B -m pytest -q -p no:cacheprovider
python -B -m src.run_ablations --seed 42 --epochs 6 --patience 2 --threads 4
```

The runner creates a new timestamped directory under `experiments_ablations/` and refuses to reuse a candidate directory or overwrite a selection lock. It saves source snapshots, environment versions, source/configuration/manifest hashes, per-epoch histories, selected checkpoints, validation predictions, test predictions with patient IDs and lengths, timing and metrics. Protected hashes cover the old model/result/log/figure directories, previous experiment directories, preprocessing configuration/manifest and app. A failure is recorded in `status.json` rather than reported as a completed study.

This is a single matched-seed comparison, not a multi-seed significance study. The historical test set has already been examined in earlier development. Final confirmation requires genuinely fresh held-out or external data. No clinical validation or generalizable improvement can be inferred solely from this run.

## Implementation and verification

New files: `src/run_ablations.py`, `tests/test_ablations.py`, and this document. Existing model/data helpers from Stages 2 and 3 are reused. Before training, the full suite passed: **56 tests in 22.75 seconds**. New tests exercise view/label consistency, validation-only selection, exclusive lock writing, and a tiny one-epoch training/checkpoint path for all three architectures.

Run directory: `experiments_ablations/e0_e2_20261127T115540010630Z`. Completed after recovery on 2026-11-30; see verified results below.

## Interrupted-run recovery (2026-11-30)

The original process was no longer running when the user requested continuation. E0 and E1 had completed all six epochs; E2 had two logged epochs and no completion summary. No selection lock or test comparison existed. Since the runner saved selected model weights but not optimizer, scheduler and RNG states, exact mid-training continuation was unavailable.

Recovery preserves the original `E2/` directory and restarts only E2 from seed 42 in `E2_restarted/`, using the original epoch budget, patience, optimizer and data protocol. It reuses E0/E1 after verifying their checkpoint hashes and verifies all 145 protected artifacts and model/data helper source hashes. `recovery_started.json` records the reason and reused/restarted candidates; `recovery_source/` records the recovery implementation. The original source snapshot and original configuration remain intact. Recovery refuses to start after test selection is locked and uses an exclusive recovery record to prevent duplicate recovery launches.

New recovery code: `src/recover_ablations.py`. `src/run_ablations.py` now exposes the unchanged final evaluation flow as a function and records the actual candidate directory name in checkpoint metadata. Tests cover recovery rejection and restarted-directory checkpoint paths. `pytest.ini` limits test discovery to `tests/`: the first regression attempt discovered duplicate archived test modules in source snapshots; no experimental failure resulted from that test-collection error. The corrected full suite passed **57 tests in 6.58 seconds**.

Recovery command used:

```text
python -B -m src.recover_ablations e0_e2_20261127T115540010630Z
```

E0 had long wall-clock interruptions during its original fit. Its recorded training time includes those delays and must not be presented as a clean architectural speed comparison. Recovery completion time measures the recovery invocation, not total elapsed time since the original launch.

## Verified outcome (2026-11-30)

**E1 was selected by validation AP before loading test data.** All candidates completed six epochs. Selected epochs: E0=6, E1=6, E2=5. The E2 restart exactly reproduced the original attempt's first two epochs' validation metrics. E0's weights and saved test predictions exactly match the existing weighted-BCE incumbent. These are observed reproducibility checks, not assumptions.

| Model | Validation AP | Test ROC-AUC | Test PR-AUC (AP) | Precision | Recall | F1 | Validation threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0: missingness TCN | 0.064274 | 0.782348 | 0.063286 | 9.843% | 16.405% | 12.304% | 0.750050 |
| E1: plus elapsed time (selected) | 0.069200 | 0.789215 | 0.069242 | 10.160% | 18.856% | 13.205% | 0.704579 |
| E2: plus temporal attention | 0.068752 | 0.775894 | 0.066409 | 8.606% | 22.974% | 12.521% | 0.839485 |

All test metrics cover the same 6,051 patients, 222,297 valid hourly records and 3,060 positive hourly labels. They are hourly metrics, not patient-level diagnosis rates or measured onset lead times. PR-AUC here means sklearn average precision, not trapezoidal integration.

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| E0 | 214,639 | 4,598 | 2,558 | 502 |
| E1 | 214,135 | 5,102 | 2,483 | 577 |
| E2 | 211,771 | 7,466 | 2,357 | 703 |

E1 improved test AP by 0.005956 and F1 by approximately 0.901 percentage points versus E0. At each model's independently validation-selected threshold, E1 detected 75 additional positive hours but produced 504 additional false-positive hours. E2 had higher recall but lower AP, precision and F1 than E1. Attention did not improve the primary selection metric over elapsed-time inputs alone in this run. This is a measured single-seed result, not a significance claim or proof of generalization.

| Model | Recorded training seconds | Median forward batch ms | P95 forward batch ms |
|---|---:|---:|---:|
| E0 | 1624.58 | 8.34 | 9.56 |
| E1 | 323.70 | 9.04 | 15.02 |
| E2 restarted fit | 200.37 | 14.58 | 18.56 |

Training timings span different sessions, machine load and interruptions and are **not comparable measures of model speed**. The abandoned E2 attempt is excluded from the restarted-fit duration but retained on disk. Forward timings were measured in the completed evaluation session on the same batch of 64 patients (72 padded rows, 2,541 valid hours), four CPU threads. Timing variation remains; these are not production latency guarantees.

## Artifacts and final checks

- `selection_locked.json`: validation-only choice and frozen checkpoint hashes; its hash remains unchanged.
- `E0/`, `E1/`, `E2_restarted/`: completed checkpoints, logs and validation predictions. `E2/` retains the interrupted attempt.
- `test_comparison.json`, `metrics_summary.csv`: full metrics and timing; the frozen incumbent is included as a reference.
- `*_test_predictions.npz`: labels/scores with patient IDs and lengths. These NPZ files are ignored by Git and must accompany an artifact release if prediction-level reproduction is required.
- `ablation_comparison.png`: validation learning curves and descriptive test AP comparison.
- `prediction_verification.json`: independently recomputed AP, ROC-AUC, precision, recall, F1 and confusion counts from saved predictions; exact test manifest ID coverage and equal label/length ordering across candidates; E0/incumbent score equality.
- `status.json`: complete; **145 protected files verified unchanged**.
- New reporting utility: `src/summarize_ablations.py`. Recreate the CSV/figure and verify predictions with `python -B -m src.summarize_ablations e0_e2_20261127T115540010630Z`.
- Full regression suite: **57 passed**. Both trained E1 and E2 passed the checkpoint loader and real 48-row upload inference path. The existing UI readiness check also passed and verified its 56 original artifact hashes.

The chart was visually inspected for labels and clipping. No package installation, UI model switch, commit or push was performed. Stage 4 is complete; Stage 5 imbalance comparisons remain approval-gated. Multi-seed confirmation, external validation, explanation validation and later UI integration remain outstanding project work.
