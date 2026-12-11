"""Validation-only context-length audit for the locked hourly checkpoint."""
import json
from pathlib import Path

import pandas as pd

from .performance_study import BASE, Cohort, infer, load_model, metrics, PREVIOUS
from .study import ROOT, best_f1_threshold


def main():
    out = ROOT / "experiments_performance/performance_20261202T160216683485Z"
    source = json.loads((PREVIOUS / "selection_locked.json").read_text(encoding="utf-8"))["selected"]
    checkpoint = ROOT / source["checkpoint"]
    full = Cohort("val")
    model = load_model(BASE, checkpoint)
    rows = []
    for cap in (48, 72, 96, None):
        data = Cohort(source=full, cap=cap)
        y, score = infer(model, data, BASE)
        threshold = best_f1_threshold(y, score)
        result = metrics(y, score, threshold)
        rows.append({"context_rows": cap or "full", "patients": data.counts()["patients"],
                     "hours": data.hours, "positive_hours": data.positives,
                     "prevalence": data.positives / data.hours, **result,
                     "threshold_selected_on_this_validation_slice": True,
                     "test_used": False})
    pd.DataFrame(rows).to_csv(out / "sequence_length_validation.csv", index=False)
    (out / "sequence_length_validation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
