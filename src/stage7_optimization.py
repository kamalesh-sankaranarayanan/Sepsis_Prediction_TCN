"""Stage 7: isolated sequence-length and longer-training validation experiments."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

import torch

from .performance_study import BASE, Cohort, fit_candidate, read
from .study import ROOT, sha256


PREVIOUS = ROOT / "experiments_final/final_20261130T055449279861Z"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume")
    args = parser.parse_args()
    base = ROOT / "experiments_stage7"
    base.mkdir(exist_ok=True)
    out = base / (args.resume or dt.datetime.now(dt.timezone.utc).strftime("stage7_%Y%m%dT%H%M%S%fZ"))
    if not args.resume:
        out.mkdir()
        frozen = read(PREVIOUS / "preservation_hashes.json")
        if any(sha256(ROOT / p) != d for p, d in frozen.items()):
            raise RuntimeError("Protected artifact changed before Stage 7")
        (out / "preservation.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
        (out / "protocol.json").write_text(json.dumps({
            "architecture": "E1 causal time-aware TCN",
            "loss": "BCE",
            "optimizer": "Adam lr=0.001 weight_decay=0.0001",
            "batch_size": 64,
            "dropout": 0.2,
            "patient_splits_fixed": True,
            "validation_policy": "all candidates evaluated on identical first72 validation timestamps",
            "sequence_lengths": [48, 72, 96, "full"],
            "long_training_epochs": 20,
            "patience": 3,
            "test_used_for_selection": False,
            "device": "cuda" if torch.cuda.is_available() else "cpu"
        }, indent=2), encoding="utf-8")
        source = out / "source"
        source.mkdir()
        for name in ("performance_study.py", "stage7_optimization.py"):
            shutil.copyfile(ROOT / "src" / name, source / name)
    else:
        out = out.resolve()
        if not out.is_dir():
            raise ValueError("Stage 7 run does not exist")
    (out / "status.json").write_text(json.dumps({"status": "running"}, indent=2), encoding="utf-8")
    print(f"OUTPUT {out}", flush=True)
    train_full = Cohort("train")
    val_full = Cohort("val")
    train72 = Cohort(source=train_full, cap=72)
    val72 = Cohort(source=val_full, cap=72)
    (out / "cohorts.json").write_text(json.dumps({
        "train_full": train_full.counts(), "validation_full": val_full.counts(),
        "common_validation": val72.counts(),
        "common_validation_policy": "first72 rows per eligible patient"
    }, indent=2), encoding="utf-8")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    candidates = []
    for cap in (48, 72, 96, None):
        cfg = {**BASE, "cap": cap, "epochs": 6, "patience": 2}
        candidates.append((f"length_{cap or 'full'}", cfg, train_full))
    candidates.append(("long_training_20ep", {**BASE, "cap": 72, "epochs": 20, "patience": 3}, train_full))
    results = []
    for name, cfg, source in candidates:
        result = fit_candidate(out, name, cfg, source, val72, 42, device)
        results.append(result)
        (out / "validation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    frozen = read(out / "preservation.json")
    changed = [p for p, d in frozen.items() if sha256(ROOT / p) != d]
    if changed:
        raise RuntimeError(f"Protected artifacts changed: {changed}")
    (out / "status.json").write_text(json.dumps({"status": "complete", "protected_files_verified": len(frozen), "test_used_for_selection": False}, indent=2), encoding="utf-8")
    print(f"COMPLETE {out}", flush=True)


if __name__ == "__main__":
    main()
