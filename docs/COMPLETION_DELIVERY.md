# Final completion delivery — 2026-12-02

The final study is `experiments_final/final_20261130T055449279861Z`. Its `FINAL_REPORT.md` is the consolidated report; historical reports and experiments remain preserved.

## Files added for this completion task

- `src/completion_data.py`: cached patient data and separate censored future-label targets.
- `src/complete_study.py`: controlled loss selection, explanations, horizon experiments and independent seed repeats, with explicit recovery.
- `src/practical_explanations.py`: grouped permutation importance, training-donor sensitivity and E2 attention exports.
- `src/completion_catalog.py`: completed-study model discovery and checkpoint metadata.
- `src/demo_explanations.py`: patient feature, elapsed-time, sensitivity and attention UI panels.
- `src/finalize_study.py`: saved-prediction verification, final tables, charts, report and source/environment snapshot.
- `tests/test_completion.py`, `tests/test_completion_ui.py`, `tests/test_final_report.py`: target, explanation, application and reporting checks.
- `docs/COMPLETION_PROGRESS.md` and this delivery index: commands, recovery history and deliverables.

## Files extended for this completion task

- `src/run_ablations.py`: explicit loss choice and durable optimizer/scheduler/RNG recovery states.
- `tests/test_ablations.py`: interrupted-versus-uninterrupted recovery regression test.
- `src/inference.py`, `src/check_demo.py`: original and new-model discovery, inference and preservation checks.
- `app.py`: selected-model inference and explanations, independent E2 attention, seed/horizon results and research limitations.

Earlier time-aware/attention work also added `src/representation.py`, `src/attention.py`, `src/recover_ablations.py`, `src/summarize_ablations.py`, `tests/test_time_aware.py`, `tests/test_attention.py`, `pytest.ini` and audit documents, and changed `src/models.py`, `src/preprocess.py`, `src/sequence_builder.py` and `src/study.py`. Those existing working-tree changes were retained.

## Commands

Run the application and read-only readiness checks from the repository root:

```text
python -B -m streamlit run app.py
python -B -m src.check_demo --verify-originals
python -B -m pytest -q -p no:cacheprovider
```

The completed run used the following training/recovery and reporting commands. Starting a new study performs new training; it is unnecessary for viewing the delivered results.

```text
python -B -m src.complete_study
python -B -m src.complete_study --resume final_20261130T055449279861Z
python -B -m src.finalize_study final_20261130T055449279861Z
```

The finalizer refuses to overwrite an existing report. The report links the configurations, exact package versions, source snapshots, predictions, tables and figures needed to inspect or reproduce the study. Large Git-ignored patient/prediction files must be transferred separately. No packages were installed and no GitHub push was performed for this completion task.

## Interpretation

BCE was selected by validation average precision. It did not outperform the preserved weighted-BCE E1 on test AP or F1. E2 remains available for attention visualization, but the selected plain E1 model has no attention layer. The 6/12-hour tasks predict the first positive supplied label within the next horizon, not guaranteed warning time before clinical onset. Explanations are sensitivity analyses, not SHAP or causal evidence. This remains an academic research prototype.
