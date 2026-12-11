"""Stage 2 validation-only linear baseline on the common first-72-hour cohort."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from .performance_study import Cohort, PREVIOUS
from .study import ROOT, best_f1_threshold, metrics


def flatten(data):
    x = np.concatenate([a.numpy() for a, _ in data.items], axis=0).astype(np.float32)
    y = np.concatenate([b.numpy() for _, b in data.items], axis=0).astype(np.int8)
    return x, y


def main():
    out = ROOT / "experiments_performance/performance_20261202T160216683485Z"
    train, val = Cohort("train", cap=None), Cohort("val", cap=None)
    train72 = Cohort(source=train, cap=72)
    val72 = Cohort(source=val, cap=72)
    x_train, y_train = flatten(train72)
    x_val, y_val = flatten(val72)
    scaler = StandardScaler(with_mean=False)
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)
    model = SGDClassifier(loss="log_loss", class_weight="balanced", alpha=1e-5,
                          max_iter=30, tol=1e-4, random_state=42, average=True)
    model.fit(x_train, y_train)
    score = model.predict_proba(x_val)[:, 1]
    threshold = best_f1_threshold(y_val, score)
    result = metrics(y_val, score, threshold)
    row = {"model": "linear_logistic_SGD", "features": 120, "train_hours": len(y_train),
           "validation_hours": len(y_val), "threshold": threshold, **result,
           "test_used": False, "selection": "validation maximum F1"}
    (out / "baseline_comparison.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    pd.DataFrame([row]).to_csv(out / "baseline_comparison.csv", index=False)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
