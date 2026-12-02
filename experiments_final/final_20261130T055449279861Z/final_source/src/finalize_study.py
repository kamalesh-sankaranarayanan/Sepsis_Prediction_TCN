"""Verify final saved predictions and create new report/tables/figures, without fitting."""
import argparse
import importlib.metadata
import json
import platform
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .study import ROOT, metrics, sha256


def md_table(rows, columns):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    for row in rows:
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.6f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def verify_prediction(path, expected, allowed_ids):
    with np.load(path, allow_pickle=False) as z:
        y, score, ids, lengths = (z[k].copy() for k in ("y", "score", "patient_ids", "lengths"))
    if len(ids) != len(set(ids)) or not set(ids).issubset(allowed_ids):
        raise ValueError("Invalid prediction patient IDs")
    if len(lengths) != len(ids) or lengths.sum() != len(y) or len(y) != len(score) or not np.all(lengths > 0):
        raise ValueError("Invalid prediction lengths")
    result = metrics(y, score, expected["threshold"])
    for key in expected:
        if not np.isclose(result[key], expected[key], atol=1e-12, rtol=0):
            raise ValueError(f"Metric mismatch: {path.name}/{key}")
    return ids, lengths, score


def warning_metrics(out, result, manifest):
    h = result["horizon_hours"]
    with np.load(out/f"horizon_{h}h_test_predictions.npz", allow_pickle=False) as z:
        ids, lengths, scores = z["patient_ids"], z["lengths"], z["score"]
    positive_ids = set(manifest.loc[(manifest.split == "test") & (manifest.sepsis_positive == 1), "patient_id"])
    offset = 0
    eligible = hits_exact = hits_window = 0
    leads = []
    for pid, length in zip(ids, lengths):
        patient_score = scores[offset:offset+length]
        offset += length
        if pid not in positive_ids:
            continue
        with np.load(ROOT/"data/processed/test"/f"{pid}.npz", allow_pickle=False) as z:
            positive = np.flatnonzero(z["y"])
        if not len(positive):
            continue
        event = int(positive[0])
        landmark = event-h
        if not 0 <= landmark < length:
            continue
        eligible += 1
        hits_exact += bool(patient_score[landmark] >= result["test"]["threshold"])
        window = np.flatnonzero(patient_score[landmark:min(event, length)] >= result["test"]["threshold"])
        if len(window):
            hits_window += 1
            leads.append(event-(landmark+int(window[0])))
    return {"horizon_hours": h, "event_patients_with_exact_landmark": eligible,
            "sensitivity_at_exact_h_before_first_label": hits_exact/eligible if eligible else None,
            "event_sensitivity_within_available_warning_window": hits_window/eligible if eligible else None,
            "detected_event_patients": hits_window,
            "median_first_alert_lead_hours_before_label": float(np.median(leads)) if leads else None,
            "definition": "Event patients with recorded row at event-h inside first72 inputs; available window may be capped at72. Not clinical-onset timing."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    args = parser.parse_args()
    base = (ROOT/"experiments_final").resolve()
    out = (base/args.run_name).resolve()
    if out.parent != base:
        parser.error("Run must be a direct child of experiments_final")
    read = lambda name: json.loads((out/name).read_text(encoding="utf-8"))
    if read("status.json")["status"] != "complete":
        raise ValueError("Study must finish before reporting")
    if (out/"FINAL_REPORT.md").exists():
        raise FileExistsError("Refusing to overwrite an existing report")
    protocol, selected = read("protocol.json"), read("selected_result.json")
    losses, horizons = read("loss_comparison.json"), read("horizon_results.json")
    seeds, aggregate = read("seed_results.json"), read("seed_summary.json")
    explanation = read("explanation_summary.json")
    manifest = pd.read_csv(ROOT/"data/processed/split_manifest.csv")
    allowed = set(manifest.loc[manifest.split == "test", "patient_id"])
    checks = []
    prediction_cases = [("selected", selected["test"])] + [(f"seed_{row['seed']}", row["test"]) for row in seeds if row["seed"] != 42] + [(f"horizon_{r['horizon_hours']}h", r["test"]) for r in horizons]
    for name, expected in prediction_cases:
        ids, lengths, score = verify_prediction(out/f"{name}_test_predictions.npz", expected, allowed)
        if not name.startswith("horizon") and set(ids) != allowed:
            raise ValueError("Incomplete hourly test cohort")
        checks.append({"name": name, "patients": len(ids), "hours": len(score), "metrics_recomputed": True})
    frozen = read("preservation_hashes.json")
    if any(sha256(ROOT/p) != digest for p, digest in frozen.items()):
        raise ValueError("Protected artifacts changed")
    loss_rows = [{"Loss": row["loss"], "Validation AP": row["validation"]["auprc"],
                  "Validation F1": row["validation"]["f1"], "Epoch": row["best_epoch"],
                  "Threshold": row["validation"]["threshold"], "Reused": row.get("reused", False)} for row in losses]
    seed_rows = [{"Seed": row["seed"], **{k: row["test"][k] for k in ("auroc", "auprc", "precision", "recall", "f1")}} for row in seeds]
    horizon_rows = [{"Horizon": r["horizon_hours"], "Eligible train": r["cohort"]["train"]["eligible_patients"],
                     "Eligible val": r["cohort"]["validation"]["eligible_patients"],
                     "Eligible test": r["cohort"]["test"]["eligible_patients"],
                     **{k: r["test"][k] for k in ("auroc", "auprc", "precision", "recall", "f1")}} for r in horizons]
    aggregate_rows = [{"Metric": k, "Mean": v["mean"], "Sample SD": v["std_ddof1"]} for k, v in aggregate["test"].items()]
    warnings = [warning_metrics(out, result, manifest) for result in horizons]
    warning_rows = [{"Horizon": row["horizon_hours"], "Eligible event patients": row["event_patients_with_exact_landmark"],
                     "Exact-horizon sensitivity": row["sensitivity_at_exact_h_before_first_label"],
                     "Window event sensitivity": row["event_sensitivity_within_available_warning_window"],
                     "Median alert lead hours": row["median_first_alert_lead_hours_before_label"]} for row in warnings]
    (out/"warning_metrics.json").write_text(json.dumps(warnings, indent=2), encoding="utf-8")
    tables = out/"tables"; tables.mkdir()
    for name, rows in (("losses", loss_rows), ("seeds", seed_rows), ("seed_summary", aggregate_rows), ("horizons", horizon_rows), ("warning_metrics", warnings)):
        pd.DataFrame(rows).to_csv(tables/f"{name}.csv", index=False)
    figures = out/"figures"; figures.mkdir()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].bar([r["Loss"] for r in loss_rows], [r["Validation AP"] for r in loss_rows], color="#0f766e")
    axes[0].set(title="Loss selection: validation AP", ylabel="Average precision")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar([str(r["Seed"]) for r in seed_rows], [r["auprc"] for r in seed_rows], color="#6366f1")
    axes[1].set(title="Selected loss: test AP by seed", xlabel="Seed", ylabel="Average precision")
    axes[2].bar([str(r["Horizon"])+"h" for r in horizon_rows], [r["auprc"] for r in horizon_rows], color="#b45309")
    axes[2].set(title="Separate first-label horizon tasks", ylabel="Test average precision")
    fig.suptitle("Descriptive results; previously examined test set; no significance claim")
    fig.tight_layout(); fig.savefig(figures/"final_comparison.png", dpi=180); plt.close(fig)
    m = selected["test"]
    fig, ax = plt.subplots(figsize=(5, 4))
    matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(np.log1p(matrix), cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}", ha="center", va="center", color="black", bbox={"facecolor":"white", "alpha":.8, "edgecolor":"none"})
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"],
           xlabel="Prediction", ylabel="Supplied label", title="Selected hourly model: confusion counts")
    fig.tight_layout(); fig.savefig(figures/"selected_confusion.png", dpi=180); plt.close(fig)
    ranks = np.argsort(explanation["global"]["drop_mean"])[::-1][:10]
    feature_rows = [{"Feature": explanation["global"]["feature_names"][i], "AP drop": explanation["global"]["drop_mean"][i], "Permutation SD": explanation["global"]["drop_std"][i]} for i in ranks]
    pd.DataFrame(feature_rows).to_csv(tables/"feature_importance.csv", index=False)
    source = out/"final_source"; source.mkdir()
    for path in list((ROOT/"src").glob("*.py"))+list((ROOT/"tests").glob("*.py"))+[ROOT/"app.py", ROOT/"pytest.ini"]:
        target = source/path.relative_to(ROOT); target.parent.mkdir(exist_ok=True); shutil.copyfile(path, target)
    env = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas", "scikit-learn", "streamlit", "matplotlib", "pytest")}
    (out/"environment_versions.json").write_text(json.dumps({"python": platform.python_version(), "packages": env, "device": "CPU-only torch build"}, indent=2), encoding="utf-8")
    # A report is deliberately new; historical reports are never rewritten.
    report = f"""# Final project report: Time-Aware Attention-Enhanced TCN

Completed experimental outputs: `{out.name}`. This is a retrospective academic prototype, not a clinically validated diagnostic tool.

## 1. Problem statement
Study whether missingness, elapsed measurement time and causal temporal attention improve hourly sepsis-label classification, and separately evaluate first-label forecasting. Scores are uncalibrated model outputs, not diagnoses.

## 2. Dataset and preprocessing
PhysioNet 2019: 40,336 patient files; fixed patient splits 28,235/6,050/6,051. Training-only saved means/scales; within-patient forward fill and training-mean fallback. Original missingness is preserved. No splits, raw patient files or processed artifacts were regenerated. First 72 input rows are retained. The new cache checks stored ICULOS for observed consecutive hourly values over the full record; this is not a repeated exhaustive raw-to-processed audit.

## 3. Proposed architecture
Four 64-channel residual TCN blocks, two causal convolutions each, kernel 3, dilations 1/2/4/8, per-time LayerNorm and dropout 0.2. One hourly logit. Plain TCN receptive field is 61 rows. E0 consumes 80 channels, E1 consumes 120, E2 adds attention. The selected production-research checkpoint is E1 architecture with **{selected['selection']['loss']}**; complexity was not imposed when validation favored a simpler model.

## 4. Time-aware representation
Channels are 40 scaled clinical values, 40 indicators (1=originally missing), 40 log1p elapsed-hour values. Observations reset elapsed time to zero; missing rows increment it; leading missing rows count 1,2,3,... from record start. No future filling, elapsed clipping or extra normalization. Saved preprocessing hash binds inference to training statistics.

## 5. Causal temporal attention
E2 uses single-head scaled dot-product attention over TCN states, a residual addition and per-time LayerNorm. Future keys and padded keys/queries are excluded; fully masked rows remain finite. Weights describe allocation across temporal hidden states, not clinical feature effects or causation. The chosen E1 has no attention weights; the UI offers E2 separately rather than inventing them for E1.

## 6. Class imbalance
Compare BCE, weighted BCE and focal loss (positive alpha=0.75, gamma=2), without a hyperparameter search. Training-only retained-hour class weight is 71.847075. No validation/test oversampling. Weighted BCE seed42 was reused; BCE/focal alone were newly fitted on the same E1 architecture.

## 7. Experimental setup
Seed42 loss selection; seeds43/44 independent repeats. Batch64, Adam lr0.001, decay0.0001, gradient clip1, maximum6 epochs, validation-AP scheduler and patience2 early stopping. Highest validation AP selects checkpoint/loss; maximum validation F1 selects threshold, lowest threshold on ties. No test-based model or seed selection. PyTorch {protocol['torch']} is CPU-only; CUDA unavailable. Source snapshots, configurations, checkpoints, predictions, preservation hashes and progress logs are included. Training times are not a fair hardware benchmark because host activity/interruption varied.

## 8. Architecture and loss comparisons
Completed matched-seed E0/E1/E2 test (ROC-AUC / AP / F1): E0 0.782348 / 0.063286 / 0.123039; E1 0.789215 / 0.069242 / 0.132052; E2 0.775894 / 0.066409 / 0.125212. E1 was selected on validation; E0 exactly reproduced the frozen incumbent. Full earlier study: `experiments_ablations/e0_e2_20261127T115540010630Z`. The interrupted E2 attempt and its completed restart remain preserved.

{md_table(loss_rows, ['Loss', 'Validation AP', 'Validation F1', 'Epoch', 'Threshold', 'Reused'])}

Selected hourly test: ROC-AUC **{m['auroc']:.6f}**, AP **{m['auprc']:.6f}**, precision **{m['precision']:.6f}**, recall **{m['recall']:.6f}**, F1 **{m['f1']:.6f}**. Confusion matrix [[TN,FP],[FN,TP]] = [[{m['tn']},{m['fp']}],[{m['fn']},{m['tp']}]]. Threshold {m['threshold']:.9f}. {m['hours']:,} hours, {m['positive_hours']:,} positive labels. Exact existing E1 test evaluation reused: {selected['test_evaluation_reused']}. Nonselected new losses were not evaluated on test.

Selection follows validation AP even when test ranking differs. In this completed loss comparison, BCE's narrow validation advantage over weighted BCE did not translate to higher test AP or F1 than the previously measured weighted-BCE E1 checkpoint. The weighted checkpoint remains preserved and available for comparison; the test set was not used to reverse the locked choice. Do not describe this loss-selection stage as a universal performance improvement.

## 9. Explainability
Global importance is AP decrease after jointly permuting each feature's clinical/missing/delta trajectory among same-length patients: {explanation['global']['patients']} sampled held-out patients, {explanation['global']['hours']} valid hours, {explanation['global']['positive_hours']} positives, three permutations. {explanation['global']['movable_patients']} patients have non-singleton length groups. Negative importance is possible; variation and correlated features limit interpretation. No padded entries contribute to AP. Same-length grouping preserves delta recurrence but limits permutations.

{md_table(feature_rows, ['Feature', 'AP drop', 'Permutation SD'])}

Four deterministic test examples (two with positive labels, two without) have prefix-specific grouped training-donor score differences and separate E2 attention heatmaps. Donor is a real training patient with 72 rows. The perturbed donor history can be clinically implausible in combination with unchanged features; results are model sensitivity, not SHAP, treatment effects or clinical causation. Global and patient explanations answer different questions. See `explanations/` for plots, arrays, exact IDs and method settings.

The observed high rankings for care-unit indicators and sparsely measured features can reflect care context and measurement patterns, rather than a physiological cause of sepsis. Large permutation variability for some features further limits ranking certainty. This is a reason for external validation and context/shortcut investigation, not clinical endorsement of those features.

## 10. Early-warning evaluation
The [official label definition](https://physionet.org/content/challenge-2019/1.0.0/) sets labels positive six hours before clinical onset. These NEW tasks predict the **first positive label within the NEXT 6/12 hours**, only on pre-transition rows. They are not nominal 6/12-hour clinical-onset forecasts and do not guarantee that much warning. Inputs contain only current/past rows; full recorded future labels supply targets/follow-up, never inputs. Positive-first-row and non-monotone records are excluded. Negative targets require full horizon follow-up; post-transition rows are excluded. Separate horizon models were trained, selected and thresholded on corresponding training/validation targets. Hourly-label results remain a distinct baseline; cohort/prevalence differences prevent direct AP ranking across tasks.

{md_table(horizon_rows, list(horizon_rows[0]))}

Full exclusions, target counts and confusion matrices are in `horizon_results.json`. Exact-horizon event sensitivities and observed first-alert lead times are in `warning_metrics.json` and `tables/warning_metrics.csv`; these are first-label timings, not clinical onset timings. Right-censoring and the 72-row input limit constrain eligibility.

The `observed_transition` record category includes events beyond the retained input window. The `positive_patients` count includes only patients with at least one positive target in the scored prefix; those counts need not match. The 12-hour target also has a different prevalence and more censored controls than the 6-hour target.

{md_table(warning_rows, list(warning_rows[0]))}

## 11. Multi-seed results
{md_table(seed_rows, list(seed_rows[0]))}

{md_table(aggregate_rows, ['Metric', 'Mean', 'Sample SD'])}

Sample SD uses ddof=1. Seed42 participated in loss selection, so this is conditional descriptive seed variability, not an unbiased external performance estimate. No best seed was chosen using test data, and no statistical significance is claimed.

## 12. Limitations and future work
The test set was previously examined during development. Need genuinely fresh held-out/external validation, calibration, uncertainty and subgroup assessment. Three seeds are limited. First72 rows exclude late input history. Early-warning tasks concern a shifted label proxy and have selection/censoring effects. Feature perturbations may be unrealistic and attention is not causal. No exhaustive hyperparameter search, clinical deployment validation or complete full-stay training was performed. Reference-paper window classification and internally inconsistent reported scores are not directly comparable to these hourly metrics; see the preserved project audit.

## 13. Conclusion
The work now includes a validated time-aware representation, causal attention implementation, controlled loss selection, practical explanations, separate future-label targets, three-seed evaluation and compatible original/new-model UI paths. The selected model and its numerical results above are empirical outputs; neither architecture complexity nor low classification error alone establishes clinical utility. Original models/results remain preserved.

## Reproduction and demo commands
Run from the repository root with the recorded environment and local dataset/artifacts present:

```text
python -B -m streamlit run app.py
python -B -m src.check_demo --verify-originals
python -B -m pytest -q -p no:cacheprovider
python -B -m src.complete_study
python -B -m src.complete_study --resume RUN_DIRECTORY_NAME
python -B -m src.finalize_study RUN_DIRECTORY_NAME
```

`complete_study` starts a NEW timestamped study and reuses the fixed completed E1 baseline. Its explicit `--resume` mode reuses completed candidates and restores optimizer, scheduler and RNG state at durable epoch boundaries. An older partial fit lacking that state is preserved and restarted in a new attempt folder. Preserve failed directories and inspect status/progress before resuming. Recovery-state files are trusted local training artifacts, not arbitrary uploaded checkpoints. `finalize_study` verifies completed predictions and refuses to overwrite an existing final report. NPZ predictions/patient data are Git-ignored: transfer them separately for full artifact-level reproduction. The application performs local inference and does not save uploads. See `environment_versions.json`, `protocol.json`, `source/`, `final_source/`, `progress.jsonl`, and `verification.json`.
"""
    (out/"FINAL_REPORT.md").write_text(report, encoding="utf-8")
    verification = {"predictions": checks, "protected_files_verified": len(frozen),
                    "original_artifacts_unchanged": True,
                    "final_source_sha256": {str(p.relative_to(source)): sha256(p) for p in source.rglob("*") if p.is_file()}}
    (out/"verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print(f"Report: {out/'FINAL_REPORT.md'}")
    print(json.dumps({"protected": len(frozen), "prediction_files_verified": len(checks)}))


if __name__ == "__main__":
    main()
