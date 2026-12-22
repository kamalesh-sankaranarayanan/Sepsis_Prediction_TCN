"""Discover only completed studies and their explicitly identified checkpoints."""
import json
from pathlib import Path

from .study import ROOT


def resolve_checkpoint(base: Path, value) -> Path:
    """Resolve stored relative paths written on either Windows or POSIX."""
    path = Path(value)
    if not path.is_absolute():
        path = base / Path(str(value).replace("\\", "/"))
    return path.resolve()


def extension_models(root=ROOT):
    specs = []
    for directory in sorted((root/"experiments_ablations").glob("*"), reverse=True):
        status = directory/"status.json"
        if not status.exists() or json.loads(status.read_text())["status"] != "complete":
            continue
        lock = json.loads((directory/"selection_locked.json").read_text())
        results = json.loads((directory/"test_comparison.json").read_text())["results"]
        for candidate in lock["candidates"]:
            if candidate["name"] not in {"E1", "E2"}:
                continue
            checkpoint = resolve_checkpoint(directory, candidate["checkpoint"])
            if directory.resolve() not in checkpoint.parents:
                raise ValueError("Invalid experiment checkpoint path")
            m = next(row["test"] for row in results if row["name"] == candidate["name"])
            specs.append({**candidate, "id": directory.name+candidate["name"], "checkpoint": checkpoint,
                          "name": "E1: time-aware TCN" if candidate["name"] == "E1" else "E2: time-aware TCN + attention",
                          "threshold": candidate["validation"]["threshold"], "test": m,
                          "preprocessing_sha256": lock["preprocessing_sha256"],
                          "kind": "Completed ablation; selected on validation only if identified in study report"})
        break
    for directory in sorted((root/"experiments_final").glob("*"), reverse=True):
        status = directory/"status.json"
        if not status.exists() or json.loads(status.read_text())["status"] != "complete":
            continue
        result = json.loads((directory/"selected_result.json").read_text())
        lock = json.loads((directory/"selection_locked.json").read_text())
        if lock.get("selection_used_test") is not False:
            raise ValueError("Invalid selected-study protocol")
        candidate = lock["selected"]
        checkpoint = resolve_checkpoint(root, candidate["checkpoint"])
        if root.resolve() not in checkpoint.parents:
            raise ValueError("Invalid selected checkpoint path")
        reference = directory/"explanations/training_reference.npz"
        for spec in specs:
            spec["training_reference"] = reference
        specs.insert(0, {**candidate, "id": directory.name, "checkpoint": checkpoint,
                         "name": "Selected time-aware TCN: "+candidate["loss"],
                         "threshold": candidate["validation"]["threshold"], "test": result["test"],
                         "preprocessing_sha256": lock["preprocessing_sha256"],
                         "kind": "Final loss selected on validation AP; test previously examined",
                         "training_reference": reference,
                         "global_importance": directory/"explanations/global_importance.json",
                         "study_directory": directory, "preservation_index": directory/"preservation_hashes.json"})
        break
    return specs
