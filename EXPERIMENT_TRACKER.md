# Experiment tracker
| Experiment | Status | Validation AP | Seed |
|---|---|---:|---:|
| Stage 7 longer training | Checkpoint reproduced | .07072451 | 42 |
| Stage 7 longer training | Checkpoint reproduced | .07371175 | 43 |
| Stage 7 longer training | Checkpoint reproduced | .06727306 | 44 |
| Final six-epoch BCE | Checkpoint reproduced | .06954196 | 42 |
| Clinical derived features | Complete | .07294378 | 43 |
| Reference-inspired TCN | Complete | .05861876 | 43 |
| Fresh matched E1 | Complete, validation-selected | .07631308 | 43 |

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

## Completed matched E1 baseline and final statistics
- Fresh E1 `journal_results/training/baseline/`, seed43, best epoch11/14, AP .07631308, AUROC .80424231, F1 .14038546, 118401 params, 567.86s fit+val, threshold .0628713444. Selected on validation; checkpoint hash 72b8001ba2e69ddde418579144790ef64255435046d612b7405eaa7b10bc75b6.
- Paired AP differences fresh–historical +.002601 CI [-.005863,.013565]; clinical–fresh -.003369 CI [-.012283,.004427]; reference–fresh -.017694 CI [-.032502,-.006041], 1000 valid each. Clinical and reference additional seeds deferred.
- Exploratory historical test after validation lock: fresh AP .06614762, clinical .07107813, reference .06262995, historical Stage7 .06764726, six-epoch BCE .06694417. Clinical–fresh +.00493052 CI [-.001009,.012932]. All paired test AP comparison intervals include zero. No selection or threshold changes.
- Manuscript tables/figures at `journal_results/manuscript/`, historical test CIs at `journal_results/historical_test/`, experiment provenance JSON in each training directory. 89/89 full suite passed and artifact backup verified. Final report complete.
