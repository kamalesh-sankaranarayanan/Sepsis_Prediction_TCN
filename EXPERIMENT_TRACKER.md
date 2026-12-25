# Experiment tracker
| Experiment | Status | Validation AP | Seed |
|---|---|---:|---:|
| Stage 7 longer training | Saved result, reproduction pending | .0707243 | 42 |
| Stage 7 longer training | Saved result and lock audited | .0737117 | 43 |
| Stage 7 longer training | Saved result, reproduction pending | .06727 | 44 |
| Final six-epoch BCE | Locked result audited | .069542 | 42 |
| Clinical derived features | Pending | | |
| Reference-inspired TCN | Pending | | |

## Milestone research evidence
- All seven TCN checkpoints reproduced on common validation, AP from actual scores: E0 .06427458; E1 .06920029; E2 .06875225; six-epoch BCE .06954196; long seed42 .07072451; seed43 .07371175; seed44 .06727306.
- 1,000 paired bootstrap AP difference seed43 vs old BCE +.00416979 (CI -.00322592 to .01317092). No statistical superiority. E1 vs E0 AP CI includes zero; E2 AP not improved and AUROC lower.
- Seed43 patient sensitivity .60245, specificity .84047, warnings 48/262 observable transitions, median 4h (IQR 2–5) before dataset label; false episode burden .22708 per observed patient-day.
- Clinical seed43 training in progress, epoch 8 AP .072944. Reference-informed architecture smoke causality test passed, detailed protocol in docs/JOURNAL_PROTOCOL.md.

## Clinical screening
- Completed `journal_results/training/clinical/` seed 43, best epoch 8, stopped after epoch 11. AP .07294378 vs frozen E1 seed43 .07371175; F1 .142763 vs .137145, 120961 vs 118401 parameters. 508.14s fit+val, 1.34s validation inference. Smoke and raw/preprocessed inference concordance passed. Derived valid training rows [884913,906390,709721,63214,81411].
- Reference model running `journal_results/training/reference/`, smoke passed; first epoch 80.8s. Fresh same-environment E1 baseline rerun scheduled after completion.

## Reference screening completed
`journal_results/training/reference/` best epoch 19 of 20, AP .05861876, AUROC .79465024, F1 .12183819, 539009 params. Fit+validation 3009.91s, inference 22.68s. Validation fixed threshold .11463001. Result lower than E1 AP under same task; reference raw inference concordance passed. Fresh 120-channel E1 baseline run now started, same env/seed/budget.
