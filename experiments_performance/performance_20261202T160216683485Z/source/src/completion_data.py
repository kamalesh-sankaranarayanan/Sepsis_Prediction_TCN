"""Read-only study cache and explicit first-positive-label forecasting targets."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from .representation import model_inputs, TIME_AWARE
from .study import ROOT, split_paths, MAX_ROWS


def horizon_target(labels, horizon, cap=MAX_ROWS):
    """Predict a first positive label within the NEXT h rows, before that event.

    Only 0->1 monotone records support event timing. A positive first row is
    left-censored. No-event rows need h observed future labels; positive rows
    need an observed event within h. Future labels are targets, never inputs.
    Returns a prefix target array; post-event and uncertain trailing rows vanish.
    """
    labels = np.asarray(labels)
    if horizon < 1 or labels.ndim != 1 or not len(labels) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid horizon or labels")
    if labels[0] == 1:
        return np.empty(0, dtype=np.float32), "left_censored"
    if np.any(np.diff(labels.astype(int)) < 0):
        return np.empty(0, dtype=np.float32), "nonmonotone_labels"
    positive = np.flatnonzero(labels)
    if len(positive):
        event = int(positive[0])
        times = np.arange(min(event, cap))
        return ((event-times) <= horizon).astype(np.float32), "observed_transition"
    count = max(0, min(len(labels)-horizon, cap))
    return np.zeros(count, dtype=np.float32), "no_event_with_followup" if count else "insufficient_followup"


class Patients(Dataset):
    def __init__(self, split, horizon=None, source=None):
        self.ids, self.items, self.full_labels = [], [], []
        self.exclusions = {}
        if source is None:
            paths = split_paths(split)
            cfg = json.loads((ROOT/"data/processed/preprocessing_config.json").read_text())
            time_index = cfg["feature_names"].index("ICULOS")
            def read(path):
                with np.load(path, allow_pickle=False) as z:
                    full = z["y"].astype(np.float32)
                    stored = z["X"]
                    hours = stored[:, time_index]*cfg["training_stds"][time_index]+cfg["training_means"][time_index]
                    if (not np.all(stored[:, 40+time_index] == 1) or
                            not np.allclose(np.diff(hours), 1, atol=.001, rtol=0)):
                        raise ValueError(f"Non-hourly or missing ICULOS: {path}")
                    x = model_inputs(stored[:MAX_ROWS], TIME_AWARE)
                if not len(full) or not np.isin(full, [0, 1]).all():
                    raise ValueError(f"Invalid labels: {path}")
                return path.stem, torch.from_numpy(x), full
            # Bounded IO concurrency, deterministic manifest-sorted output order.
            with ThreadPoolExecutor(max_workers=4) as pool:
                records = list(pool.map(read, paths))
        else:
            records = [(pid, x, full) for pid, (x, _), full in zip(source.ids, source.items, source.full_labels)]
        self.original_patients = len(records)
        for pid, x, full in records:
            if horizon is None:
                target = full[:MAX_ROWS]
            else:
                target, reason = horizon_target(full, horizon)
                self.exclusions[reason] = self.exclusions.get(reason, 0)+1
            if not len(target):
                continue
            self.ids.append(pid)
            self.items.append((x[:len(target)], torch.from_numpy(target)))
            self.full_labels.append(full)
        self.hours = sum(len(y) for _, y in self.items)
        self.positives = sum(int(y.sum()) for _, y in self.items)
        if not 0 < self.positives < self.hours:
            raise ValueError("Dataset requires both target classes")
        self.pos_weight = (self.hours-self.positives)/self.positives

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]

    def counts(self):
        return {"source_patients": self.original_patients, "eligible_patients": len(self),
                "excluded_patients": self.original_patients-len(self), "hours": self.hours,
                "positive_hours": self.positives,
                "positive_patients": sum(bool(y.any()) for _, y in self.items),
                "record_categories": self.exclusions}
