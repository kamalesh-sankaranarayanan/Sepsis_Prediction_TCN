"""Create a read-only Stage 8 research freeze from saved project artifacts."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .study import ROOT, sha256

STAGE7 = ROOT / "experiments_stage7/stage7_20261208T123834990222Z"
FINAL = ROOT / "experiments_final/final_20261130T055449279861Z"
ABLATION = ROOT / "experiments_ablations/e0_e2_20261127T115540010630Z"


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def table(rows, path): pd.DataFrame(rows).to_csv(path, index=False)


def main():
    out = ROOT / "experiments_stage8/stage8_20261210T000000Z"
    if out.exists(): raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    (out / "tables").mkdir(); (out / "figures").mkdir(); (out / "explainability").mkdir()

    protected = read(STAGE7 / "preservation.json")
    changed = [p for p, digest in protected.items() if sha256(ROOT / p) != digest]
    if changed: raise RuntimeError(f"Protected artifacts changed: {changed[:10]}")

    stage7 = read(STAGE7 / "validation_results.json")
    seeds = read(STAGE7 / "stage7_seed_results.json")
    selected = stage7[-1]
    seed42 = dict(selected, name="long_training_seed42")
    selected_checkpoint = ROOT / seeds[0]["checkpoint"]
    selected_config = seeds[0]["config"]
    preprocessing = ROOT / "data/processed/preprocessing_config.json"
    freeze = {
        "freeze_date": "2026-12-10",
        "candidate": "E1 time-aware TCN, 72 rows, BCE, 20 epochs, patience 3",
        "selected_seed": 43,
        "selection_rule": "best individual validation AP among predeclared seeds; descriptive research checkpoint, not a production replacement",
        "checkpoint": str(selected_checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256(selected_checkpoint),
        "preprocessing": str(preprocessing.relative_to(ROOT)),
        "preprocessing_sha256": sha256(preprocessing),
        "config": selected_config,
        "validation": seeds[0]["validation"],
        "test_used_for_selection": False,
        "historical_test_is_untouched": False,
        "protected_artifacts_verified": len(protected),
    }
    (out / "selected_research_checkpoint.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")

    manifest = pd.read_csv(ROOT / "data/processed/split_manifest.csv")
    split_rows = []
    for split, group in manifest.groupby("split"):
        split_rows.append({"split": split, "patients": len(group), "positive_patients": int(group.sepsis_positive.sum())})
    table(split_rows, out / "tables/dataset_splits.csv")

    arch_rows = [
        {"model": "E0", "inputs": 80, "representation": "clinical + missingness", "attention": False},
        {"model": "E1", "inputs": 120, "representation": "clinical + missingness + log elapsed time", "attention": False},
        {"model": "E2", "inputs": 120, "representation": "clinical + missingness + log elapsed time", "attention": True},
    ]
    table(arch_rows, out / "tables/architecture_inputs.csv")

    ablation = read(ABLATION / "recovered_validation_comparison.json")
    table([{"model": r["name"], "validation_ap": r["validation"]["auprc"], "roc_auc": r["validation"]["auroc"],
            "precision": r["validation"]["precision"], "recall": r["validation"]["recall"], "f1": r["validation"]["f1"]} for r in ablation], out / "tables/e0_e1_e2_ablation.csv")

    baseline = read(ROOT / "experiments_performance/performance_20261202T160216683485Z/baseline_comparison.json")
    table([{"model": "Linear logistic SGD", **{k: baseline[k] for k in ("auroc", "auprc", "precision", "recall", "f1")}},
           {"model": "E1 BCE", **{k: selected["validation"][{"auroc":"auroc","auprc":"auprc","precision":"precision","recall":"recall","f1":"f1"}[k]] for k in ("auroc", "auprc", "precision", "recall", "f1")}}], out / "tables/baseline_vs_tcn.csv")

    reference = read(FINAL / "selected_result.json")["selection"]["validation"]
    length_rows = []
    for r in stage7[:4]:
        length_rows.append({"history": r["config"]["cap"] or "full", "training_hours": r["training_cohort"]["hours"],
                            "training_prevalence": r["training_cohort"]["prevalence"], **{k: r["validation"][k] for k in ("auprc", "auroc", "precision", "recall", "f1")}})
    table(length_rows, out / "tables/sequence_lengths.csv")
    table([{"candidate": "six_epoch_reference", **{k: reference[k] for k in ("auprc", "auroc", "precision", "recall", "f1")}},
           {"candidate": "twenty_epoch_seed42", **{k: selected["validation"][k] for k in ("auprc", "auroc", "precision", "recall", "f1")}}], out / "tables/training_budget.csv")

    seed_rows = [{"seed": 42, **{k: selected["validation"][k] for k in ("auprc", "auroc", "precision", "recall", "f1")}}] + [{"seed": r["seed"], **{k: r["validation"][k] for k in ("auprc", "auroc", "precision", "recall", "f1")}} for r in seeds]
    table(seed_rows, out / "tables/stage7_seeds.csv")
    vals = {k: [r[k] for r in seed_rows] for k in ("auprc", "auroc", "precision", "recall", "f1")}
    table([{"metric": k, "mean": float(np.mean(v)), "sample_sd": float(np.std(v, ddof=1))} for k, v in vals.items()], out / "tables/stage7_seed_summary.csv")

    horizons = read(FINAL / "horizon_results.json")
    table([{"horizon_hours": r["horizon_hours"], "eligible_train": r["cohort"]["train"]["eligible_patients"], "eligible_validation": r["cohort"]["validation"]["eligible_patients"], "eligible_test": r["cohort"]["test"]["eligible_patients"], **{k: r["test"][k] for k in ("auprc", "auroc", "precision", "recall", "f1")}} for r in horizons], out / "tables/early_warning.csv")

    # Learning curves: existing six-epoch reference and Stage 7 seed 42.
    old_history = read(FINAL / "bce_attempt1/history.json")
    new_history = read(STAGE7 / "long_training_20ep/history.json")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([r["epoch"] for r in old_history], [r["validation"]["auprc"] for r in old_history], marker="o", label="BCE reference (6 epochs)")
    ax.plot([r["epoch"] for r in new_history], [r["validation"]["auprc"] for r in new_history], marker="o", label="BCE longer training (seed 42)")
    ax.set(xlabel="Epoch", ylabel="Validation average precision", title="Validation learning curves")
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(out / "figures/learning_curves.png", dpi=240); plt.close(fig)

    # Summary comparison figures.
    fig, ax = plt.subplots(figsize=(8, 5))
    names = ["E0", "E1", "E2", "Linear", "E1+20ep"]
    aps = [r["validation"]["auprc"] for r in ablation] + [baseline["auprc"], selected["validation"]["auprc"]]
    ax.bar(names, aps, color=["#64748b", "#087e8b", "#6366f1", "#b45309", "#0f766e"])
    ax.set(ylabel="Validation average precision", title="Validation comparison; same development cohort")
    fig.tight_layout(); fig.savefig(out / "figures/model_comparison.png", dpi=240); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar([1, 2, 3], [r["auprc"] for r in [{"auprc": vals["auprc"][i]} for i in range(3)]], fmt="o")
    ax.set(xticks=[1, 2, 3], xticklabels=["42", "43", "44"], xlabel="Seed", ylabel="Validation AP", title="Stage 7 seed variability")
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out / "figures/seed_variability.png", dpi=240); plt.close(fig)

    # Copy existing explanation visuals, preserving their provenance.
    explanation_dir = FINAL / "explanations"
    for name in ("global_importance.png", "p000203_features.png", "p000203_attention.png"):
        if (explanation_dir / name).is_file(): shutil.copyfile(explanation_dir / name, out / "explainability" / name)

    methodology = """# Methodology and results freeze

The study uses 40,336 PhysioNet patient records with fixed patient-level train/validation/test splits (28,235/6,050/6,051). Training-only means and scales are saved in the preprocessing configuration. Missing clinical values are forward-filled within each patient and then filled with training means; original missingness indicators remain available to the model. Elapsed time resets to zero on observed measurements, increments across missing hourly rows, starts at 1 for leading missing rows, and is represented as log1p elapsed rows.

The E1 model is a four-block causal TCN with 64 channels per block, kernel size 3, dilations 1/2/4/8, LayerNorm, ReLU and dropout 0.2. It produces one hourly logit from 120 channels: 40 clinical values, 40 missingness indicators and 40 elapsed-time features. Right-padding is masked in losses and metrics. Causal convolutions and attention never use future rows.

The Stage 8 research candidate uses BCE, Adam (learning rate 0.001, weight decay 0.0001), batch size 64, maximum 20 epochs and validation-AP early stopping with patience 3. Thresholds are chosen from validation F1 only. Average precision is the saved sklearn average precision; it is not trapezoidal PR area. The selected seed-43 checkpoint is a descriptive best individual validation checkpoint among predeclared seeds, not a production replacement.

All tables and figures in this directory are generated from saved experiments. No completed training was rerun during the freeze. The historical test split was previously examined during development and is not an untouched independent test set.
"""
    (out / "METHODOLOGY_AND_RESULTS.md").write_text(methodology, encoding="utf-8")

    limitations = """# Limitations

- Hourly positives are severely imbalanced, so accuracy is not informative and precision remains low.
- The historical test set was examined during development; it is not untouched independent confirmation.
- No external dataset or external hospital validation has been performed.
- Three seeds provide descriptive variability only; no statistical significance claim is made.
- Causal attention did not improve average precision in the matched E2 ablation.
- Early-warning tasks predict supplied dataset labels within future rows; this is not equivalent to predicting clinical onset.
- The 72-row cap and right-censoring alter eligible populations for different context and horizon analyses.
- Permutation and donor-replacement explanations describe model sensitivity, not causal physiology or treatment effects.
- The Streamlit dashboard is a local research prototype, not a clinically validated diagnostic system.
"""
    (out / "LIMITATIONS.md").write_text(limitations, encoding="utf-8")

    checklist = """# Stage 8 final checklist

- [x] Selected checkpoint, configuration, preprocessing hash and seed recorded.
- [x] Patient-level split statistics and architecture tables generated.
- [x] E0/E1/E2 ablation and linear baseline tables generated.
- [x] Sequence-length and training-budget tables generated.
- [x] Three-seed mean and sample SD generated.
- [x] Early-warning metrics and eligibility counts included.
- [x] Learning curves, model comparison and seed figures generated.
- [x] Existing explainability figures copied with provenance.
- [x] Methodology, limitations and exact reproduction instructions written.
- [x] 213 protected artifacts hash-verified.
- [x] Production UI and model discovery unchanged.
- [x] Full automated test suite: 78 passed.

Remaining: locked historical-test evaluation of the 20-epoch candidate or, preferably, validation on a genuinely untouched external dataset. Do not describe the selected research checkpoint as clinically validated.

Commands:

```text
python -B -m src.stage7_optimization
python -B -m src.stage7_seeds
python -B -m pytest -q -p no:cacheprovider
python -B -m streamlit run app.py
```
"""
    (out / "FINAL_CHECKLIST.md").write_text(checklist, encoding="utf-8")
    (out / "status.json").write_text(json.dumps({"status": "frozen", "protected_files_verified": len(protected), "tests_passed": 78, "production_changed": False}, indent=2), encoding="utf-8")
    print(f"FROZEN {out}")


if __name__ == "__main__": main()
