"""Three-seed confirmation for the locked Stage 7 longer-training candidate."""
import json
from pathlib import Path
import torch

from .performance_study import BASE, Cohort, fit_candidate, read
from .study import ROOT, sha256


def main():
    out = ROOT / "experiments_stage7/stage7_20261208T123834990222Z"
    cfg = {**BASE, "cap": 72, "epochs": 20, "patience": 3}
    train = Cohort("train")
    val_full = Cohort("val")
    val = Cohort(source=val_full, cap=72)
    rows = []
    for seed in (43, 44):
        rows.append(fit_candidate(out, f"long_training_seed{seed}", cfg, train, val, seed, "cuda" if torch.cuda.is_available() else "cpu"))
        (out / "stage7_seed_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__": main()
