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

## Milestone 13:48 IST
- Clinical seed43 completed, best epoch 8 of 11, AP .07294378, AUROC .80337764, precision .10696067, recall .21459227, F1 .14276301, 120,961 parameters; total fit/validation 508.14 s, inference 1.34 s. Compared with historical seed43 E1, AP fell .000768 while F1 and specificity increased. Patient valid warning 45/262, false episodes/day .18179, normalized prefix utility .16539. Preserve negative AP result. A fresh matched E1 rerun will control the current environment after reference training.
- Raw/cached/standalone clinical inference concordance checked 12 validation patients, max input difference 0, max score difference 4.47e-8. AP .07294378 vs trapezoidal PR-AUC .07269278 (distinct metrics).
- Processed cache archive verified complete, 40,336 patient files + three metadata files, CRC all clear, 127,867,182 bytes. Bundle verified earlier. No raw data duplicated.
- Initial full regression had 6 dashboard failures solely under Streamlit 1.45.1 (repo requires >=1.51); isolated Streamlit 1.51.0 installed in workspace, rerun 81 passed/7 skipped. Original app source unchanged.
- Reference training running sequentially, first epoch took 80.8 s and second 86.2 s. Maximum remaining reference fit budget approximately 27 minutes; fresh baseline ~15–20 min, final report/bootstrap/historical test evaluation thereafter.
- Independent bundle clone completed and verified both 13fefe4 and 43a2e7d, `git fsck --no-reflogs` exit 0. Original checkout still clean at 43a2e7d.

## Milestone 14:17 IST
- Complete regression with workspace Streamlit 1.51.0 and 18 temporary fixture files (9 known raw+processed pairs) passed 89/89 tests, no skips (18.72s). Temporary local copies removed; original dataset untouched. Dataset-dependent test fixtures included read-only preprocessing/score-equivalence checks on existing historical records, no test performance evaluation or model selection.
- Targeted enhancement tests: 6 passed. Representative E1 feature-sensitivity PNG/PDF/JSON saved from existing training-donor method and fixed validation warning case.
- Reference screening at epoch 14 best AP .056339, still below E1, predeclared patience/budget continuing. Matched E1 fresh run is queued to start only after reference process completes. Updated aggregate result writer to preserve all completed models when running a single additional candidate. Training source commits 0b3777f for clinical/reference; 3c87bbf for matched baseline if no changes before launch.

## Milestone 14:34 IST
- Reference-inspired TCN completed all 20 epochs; best epoch 19, AP .05861876, AUROC .79465024, precision .08609633, recall .20831958, F1 .12183819, accuracy .95932749, 539009 params. Fit+validation 3009.91s (~50.17 min), inference 22.68s. Patient sensitivity .37615, specificity .91648, valid warnings 26/262, false alarms/day .06890, median lead 3h (IQR 1.25–4.75), prefix utility .14907. Lower AP than frozen E1.
- Reference raw/cached/standalone score equivalence checked 12 real validation patients, max input difference 0, score difference 1.04e-7. AP .05861876 vs trapezoidal PR-AUC .05837861.
- Fresh E1 seed43 baseline automatically started sequentially after reference completed. Next: matched comparator, complete manuscript tables and paired intervals, provenance, validation selection lock, exploratory historical test, final report and commit. Deadline remains 26 Dec noon IST.
