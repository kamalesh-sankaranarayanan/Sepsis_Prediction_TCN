"""Verify saved predictions and export a descriptive Stage 4 table and figure."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix

from .study import ROOT, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    args = parser.parse_args()
    base = (ROOT/"experiments_ablations").resolve()
    out = (base/args.run_name).resolve()
    if out.parent != base:
        parser.error("Run must be a direct child of experiments_ablations")
    status = json.loads((out/"status.json").read_text())
    if status["status"] != "complete":
        raise ValueError("Only completed runs can be summarized")
    if sha256(out/"selection_locked.json") != status["selection_lock_sha256"]:
        raise ValueError("Selection lock hash mismatch")
    result = json.loads((out/"test_comparison.json").read_text())
    lock = json.loads((out/"selection_locked.json").read_text())
    manifest = pd.read_csv(ROOT/"data/processed/split_manifest.csv")
    expected_ids = sorted(manifest.loc[manifest.split == "test", "patient_id"])
    rows, saved = [], {}
    for entry in result["results"]:
        name, m = entry["name"], entry["test"]
        with np.load(out/f"{name}_test_predictions.npz", allow_pickle=False) as z:
            y, score, ids, lengths = (z[key].copy() for key in ("y", "score", "patient_ids", "lengths"))
        assert ids.tolist() == expected_ids
        assert len(lengths) == len(ids) and np.all((lengths >= 1) & (lengths <= 72))
        assert lengths.sum() == len(y) == len(score) == m["hours"]
        assert np.isin(y, [0, 1]).all() and np.isfinite(score).all()
        assert np.all((score >= 0) & (score <= 1))
        tn, fp, fn, tp = confusion_matrix(y, score >= m["threshold"], labels=[0, 1]).ravel()
        assert [int(tn), int(fp), int(fn), int(tp)] == [m[k] for k in ("tn", "fp", "fn", "tp")]
        recalculated = {"auprc": average_precision_score(y, score), "auroc": roc_auc_score(y, score),
                        "precision": tp/max(tp+fp, 1), "recall": tp/max(tp+fn, 1),
                        "f1": 2*tp/max(2*tp+fp+fn, 1)}
        for key, value in recalculated.items():
            assert np.isclose(value, m[key], rtol=0, atol=1e-12), (name, key)
        saved[name] = (y, score, lengths)
        rows.append({"name": name, **m, "training_seconds": entry["training_seconds"],
                     "median_batch_inference_ms": entry["inference"]["median_batch_seconds"]*1000})
    for name, (y, score, lengths) in saved.items():
        np.testing.assert_array_equal(y, saved["E0"][0])
        np.testing.assert_array_equal(lengths, saved["E0"][2])
    np.testing.assert_array_equal(saved["E0"][1], saved["frozen_incumbent"][1])
    table = pd.DataFrame(rows)
    table.to_csv(out/"metrics_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for spec in lock["candidates"]:
        history = json.loads((out/spec["checkpoint"]).with_name("history.json").read_text())
        axes[0].plot([r["epoch"] for r in history], [r["validation"]["auprc"] for r in history],
                     marker="o", label=spec["name"])
    axes[0].set(xlabel="Epoch", ylabel="Validation average precision", title="Checkpoint selection uses validation")
    axes[0].legend()
    candidates = table[table.name.isin(["E0", "E1", "E2"])]
    axes[1].bar(candidates.name, candidates.auprc, color=["#64748b", "#0f766e", "#6366f1"])
    axes[1].set(ylabel="Test average precision", title="Frozen test comparison (descriptive)", ylim=(0, .09))
    for i, value in enumerate(candidates.auprc):
        axes[1].text(i, value+.001, f"{value:.5f}", ha="center")
    fig.suptitle("E1 selected on validation | One seed; previously examined test set")
    fig.tight_layout()
    fig.savefig(out/"ablation_comparison.png", dpi=180)
    plt.close(fig)
    report = {"saved_predictions_verified": list(saved), "test_patients": len(expected_ids),
              "test_hours": len(saved["E0"][0]), "e0_incumbent_predictions_identical": True,
              "selection_lock_hash_verified": True,
              "scope": "Saved-prediction metric/ID/length verification; not a new raw correspondence audit"}
    (out/"prediction_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
