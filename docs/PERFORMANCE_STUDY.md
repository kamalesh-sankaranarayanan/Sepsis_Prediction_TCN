# Controlled performance study

Requested 2026-12-02. Existing production inference, UI, processed data, patient splits and historical results must remain unchanged. The active output is `experiments_performance/performance_20261202T160216683485Z`.

## Evaluation contract

- New model/checkpoint/threshold selection uses validation only. The new runner does not load test features or test predictions. It inspects test patient IDs only to check disjoint manifest membership.
- Average precision is the existing step-weighted sklearn AP, not trapezoidal PR area. Classification uses `score >= threshold`, excluding padding.
- Compare all primary validation predictions on the same patients and first 72 hourly rows. Sequence variants change training-prefix length (48, 72, 96, full). The 48-trained model is also evaluated causally on 72-row inputs; TCN parameters permit variable lengths. This is not a sliding-window context-length experiment. Native-prefix validation scores are supplementary and never used for model selection.
- Keep original supplied hourly labels. No forecasting relabeling, future filling or patient-boundary crossing is introduced.
- The full training negative/positive ratio is recomputed after each training-prefix cap. Weighted BCE candidates multiply that training-only ratio by 0.125, 0.25, 0.5 or 1.0.
- Focal comparisons use (alpha, gamma) = (0.75, 2), (0.75, 1), (0.5, 2). Patient-balanced sampling is one separate BCE candidate; it samples whole training patients, not individual disconnected hours. Validation is never resampled.
- Matched imbalance candidates use the same E1 architecture, seed42, batch64, Adam, six-epoch maximum and patience2. The historical BCE/weighted/focal outputs are reused and re-inferred on the common validation cohort.
- After loss and length selection, one-factor alternatives test learning rate 0.0003, dropout 0.35, weight decay 0.001, four 96-channel blocks, kernel5, existing causal attention on, and a 12-epoch/patience3 convergence check. Each uses the selected anchor for its other settings. This is an adaptive bounded search, not exhaustive optimization.
- Lock the candidate before seeds43/44. Report all three seeds and sample SD against the existing original BCE seeds42/43/44, using the same validation procedure. No best-seed selection, significance claim or test-based reversal.
- Maximum-F1 and recall-at-least 30/50/70/90% operating points use exact validation PR thresholds. Recall targets maximize precision subject to the target, with the highest threshold on ties. Threshold changes cannot improve AP or ROC-AUC.

## Commands and recovery

```text
python -B -m pytest -q -p no:cacheprovider tests/test_performance_study.py
python -B -m src.performance_study --audit-only
python -B -m src.performance_study --resume performance_20261202T160216683485Z
```

`--audit-only` creates a separate study and stops after the audit and threshold tables. The resume command completes its remaining experiments in order. A plain invocation creates a new run; avoid duplicate launches. Durable epoch states include optimizer, scheduler, and random generator state. Completed candidate results are reused; historical checkpoint files are copied into the new run, never overwritten.

The first targeted test run exposed a one-class synthetic cohort and an overly tight float32 batching tolerance. The cohort now rejects single-class inputs explicitly; the synthetic truncation case retains both classes, and causal/padding comparisons use absolute tolerance 1e-6. The corrected suite passed all 8 cases. These were pre-experiment test failures, not omitted model experiments.

## Deliverables and limits

The run records `metric_audit.json`, threshold tables, candidate configurations/checkpoints/histories, validation predictions with patient IDs and lengths, validation comparison CSV, PR/ROC curves and points, confusion matrices, multi-seed summaries, a locked selection, and `REPORT.md`.

The final report must be based on completed saved results. Improvement is not guaranteed for all metrics simultaneously. Repeated validation selection makes those estimates optimistic; the historically examined test set is not an untouched independent test set. A fresh external cohort remains necessary before clinical or generalization claims. No production or UI promotion is automatic.
