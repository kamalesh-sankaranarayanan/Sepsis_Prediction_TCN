# Progress
Phase 0: isolated clone created. Original D: harish clean at 43a2e7d; origin/harish fetched at 13fefe4, ten commits ahead. Backup refs and complete verified bundle created.
Dataset on D: remains intact; manifest and preprocessing hashes match; 28,235/6,050/6,051 files available.
Phase 1 next: reproduce checkpoints and evaluate alerts at fixed thresholds, then patient bootstrap.
Deadline 26 December 2026 noon IST. CPU only, eight logical cores, prior six-epoch runs around 20 min.

## Milestone 13:41 IST
- Phase 0 complete: source/config audit, authoritative reference PDF pages 5–14, official challenge scorer retrieved and cross-checked against 1,274 synthetic cases. Original source untouched; isolated branch baseline preserved. Processed-cache backup archive in progress.
- Phase 1 complete: all seven historical TCN checkpoints reproduced validation AP. Seed43 locked threshold classified one fewer positive hour than recorded (near-threshold numerical portability); ranking metrics reproduced to <2e-7. Patient-level comparison CSV/JSON and patient tables saved; no test data used for research selection.
- Phase 2 complete: 1,000 patient cluster resamples, all valid; paired AP difference E1 vs E0 .004926, 95% CI [-.003063,.013495]; Stage7 seed43 vs six-epoch BCE .004170 [-.003226,.013171]. Preliminary figure/table suite saved.
- Phase 3 running: matched clinical features, seed43, 20 max epochs, patience 3. Targeted tests passed (3 evaluation + 2 clinical/reference). Latest epoch 8 AP .072944, F1 .142763 (interim, not final). CPU ~38–54 sec/epoch, no GPU. Reference model follows sequentially after clinical. Full regression and final report pending.
- Next: monitor runs, archive verification, new candidate paired bootstrap, external inference consistency, full regression, update manuscript and freeze. Deadline remains 26 Dec noon IST.
