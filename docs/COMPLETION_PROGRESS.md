# Final completion progress

Authorized by the user's supplied completion task on 2026-11-30. This supersedes the earlier stage-by-stage approval gates for the remaining work. Existing E0/E1/E2 checkpoints, reports and dataset splits are retained.

## Reuse audit and fixed decisions

- Reuse completed E1 weighted-BCE seed 42 (validation-selected architecture), E0 reference and E2 attention checkpoint. Do not retrain these.
- Compare only BCE and focal loss against the reused weighted-BCE result, on the same E1 architecture and six-epoch/patience-two training protocol. Focal alpha=0.75 and gamma=2 are fixed, not searched.
- Select loss by validation average precision, threshold by validation F1. Evaluate only the selected loss on test; reuse existing exact E1 test predictions if weighted BCE wins.
- PyTorch 2.8.0+cpu reports CUDA unavailable and zero devices. No GPU or package installation is attempted.
- Practical XAI: grouped trajectory permutation, training-donor feature replacement, and E2 temporal attention. These are not SHAP or causal explanations. Exclude padding and future rows.
- Horizon task: first positive **label within the next** 6 or 12 hours, using current/past inputs, with first-72-row inputs and full recorded labels for follow-up. Exclude positive-first-row records and non-monotone labels; censor negative rows without full follow-up. This is not a guarantee of 6/12 hours of warning. Challenge labels already start six hours before clinical onset. Source: https://physionet.org/content/challenge-2019/1.0.0/.
- Train a separate model for each horizon, retaining the hourly-label baseline. Do not relabel an hourly classifier's scores as validated future forecasts.
- Repeat selected hourly configuration at seeds 43 and 44; combine with seed 42 for descriptive mean/sample SD. No seed selection or significance claim.

## Files and commands so far

New: `src/completion_data.py`, `src/practical_explanations.py`, `src/complete_study.py`, `tests/test_completion.py`. Extended `src/run_ablations.py` with explicit BCE/weighted-BCE/focal choice; weighted BCE remains its default.

```text
python -B -m pytest -q -p no:cacheprovider tests/test_completion.py tests/test_ablations.py
python -B -m src.complete_study
```

Targeted tests: **12 passed in 6.25 seconds**. Test cases cover horizon transitions/censoring, finite losses/gradients, grouped clinical/missing/delta perturbations, prefix invariance and padding exclusion.

Active output directory: `experiments_final/final_20261130T055449279861Z`. This directory contains a fixed protocol, source snapshot, artifact preservation hashes and append-only `progress.jsonl`. Final outcomes must be read from saved outputs; none are assumed while the process runs.

## Recovery on 2026-12-01

The previous process was absent after three BCE epochs. The partial `bce/` directory is retained. No loss choice or test evaluation had occurred. Added explicit `--resume` support, completed-candidate reuse, protected-source/artifact verification, and durable epoch states containing optimizer, scheduler, Python/NumPy/PyTorch and DataLoader RNG states. Old partial attempts without recovery state restart in a newly named attempt directory. A regression test compares interrupted/resumed training with an uninterrupted dropout-enabled run.

```text
python -B -m pytest -q -p no:cacheprovider tests/test_ablations.py tests/test_completion.py
python -B -m src.complete_study --resume final_20261130T055449279861Z
```

## Completed on 2026-12-02

Resumed the interrupted focal fit from its durable epoch state; completed loss selection, explanations, both horizon models and seeds 43/44. Original partial attempts remain preserved. No experiment failed in the final resumed run. The earlier process interruptions and BCE restart are documented above and in the run's recovery snapshots/progress log.

BCE won validation AP (0.069542 versus weighted BCE 0.069200 and focal 0.064422). Its hourly test AUROC/AP/F1 are 0.795676/0.066944/0.121677. The prior weighted E1 has higher test AP/F1; the locked validation choice was not reversed using test results. Three-seed mean/sample SD: AUROC 0.790424/0.009155, AP 0.066145/0.000692, precision 0.088965/0.006833, recall 0.224510/0.035513, F1 0.126640/0.004554.

Separate 6-hour and 12-hour first-label tasks completed with 5,988 and 5,874 eligible test patients. Their AP/F1 are 0.035739/0.073043 and 0.078377/0.142369. Different cohorts and target prevalence prevent direct cross-task performance ranking. Global permutations and four patient examples, including separate E2 attention plots, were exported.

Final commands executed:

```text
python -B -m src.complete_study --resume final_20261130T055449279861Z
python -B -m pytest -q -p no:cacheprovider
python -B -m src.check_demo --verify-originals
python -B -m src.finalize_study final_20261130T055449279861Z
git diff --check
```

Final full suite: **69 passed in 9.11 seconds**, including completed-model UI feature/global explanation rendering and E2 attention. Readiness check: selected BCE model, 48 real-patient hours inferred, **213 protected files verified unchanged**. Final report verification recomputed metrics for **five prediction files** (primary hourly, two additional seeds, two horizons) and checked their patient membership/length consistency. No current test failures. `git diff --check` passed; Git reports only its Windows line-ending conversion notices.

Delivery index: `docs/COMPLETION_DELIVERY.md`. Report: `experiments_final/final_20261130T055449279861Z/FINAL_REPORT.md`; supporting CSV tables, figures, environment versions, final source hashes and verification JSON are in that same run directory. No packages installed, no new push, and no dataset/split regeneration.
