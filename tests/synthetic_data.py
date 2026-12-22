"""Small deterministic PSV fixtures for tests that do not require PhysioNet files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def synthetic_patient_bytes(root: Path, rows: int = 80, labels: bool = True) -> bytes:
    cfg = json.loads((root / "data/processed/preprocessing_config.json").read_text(encoding="utf-8"))
    names = cfg["feature_names"]
    values = np.full((rows, len(names)), np.nan, dtype=np.float64)
    for i, name in enumerate(names):
        if name == "ICULOS":
            values[:, i] = np.arange(1, rows + 1)
        elif name != "SepsisLabel":
            values[:, i] = np.linspace(float(i), float(i) + 1, rows)
    values[:2, 0] = np.nan
    values[2, 0] = 1.0
    frame = pd.DataFrame(values, columns=names)
    if labels:
        frame["SepsisLabel"] = (np.arange(rows) >= rows - 3).astype(int)
    return frame.to_csv(index=False, sep="|").encode("utf-8")
