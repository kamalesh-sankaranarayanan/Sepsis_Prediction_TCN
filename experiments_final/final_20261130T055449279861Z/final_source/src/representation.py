"""Versioned model inputs; stored observation masks always mean 1=observed."""
from __future__ import annotations

import numpy as np

MISSINGNESS = "clinical_missingness_v1"
TIME_AWARE = "clinical_missingness_log_delta_v1"


def input_metadata(representation: str = MISSINGNESS, n_features: int = 40) -> dict:
    if representation not in {MISSINGNESS, TIME_AWARE}:
        raise ValueError(f"Unknown input representation: {representation}")
    if n_features < 1:
        raise ValueError("n_features must be positive")
    blocks = ["scaled_clinical", "missingness_1_is_missing"]
    if representation == TIME_AWARE:
        blocks.append("log1p_elapsed_hourly_rows")
    return {"representation": representation, "n_input": len(blocks) * n_features,
            "n_features": n_features, "channel_blocks": blocks,
            "elapsed_initialization": "leading missing rows: 1,2,3,...; observed: 0",
            "elapsed_transform": "log1p; no clipping or additional normalization"}


def elapsed_hours(observed: np.ndarray) -> np.ndarray:
    """Hourly recurrence: observed=0; missing=previous delta+1, initialized at 0.

    Each call starts a new patient's record. Leading gaps measure time in that
    record, not a known pre-admission measurement time. Requires hourly rows.
    """
    observed = np.asarray(observed)
    if observed.ndim != 2 or not np.isin(observed, [0, 1]).all():
        raise ValueError("observed must be a two-dimensional binary mask")
    delta = np.zeros(observed.shape, dtype=np.float32)
    previous = np.zeros(observed.shape[1], dtype=np.float32)
    for t, row in enumerate(observed):
        previous = np.where(row.astype(bool), 0, previous + 1)
        delta[t] = previous
    return delta


def model_inputs(stored: np.ndarray, representation: str = MISSINGNESS,
                 n_features: int = 40) -> np.ndarray:
    """Adapt stored [clinical, observed, log_delta] without changing the file.

    Validate delta recurrence when consuming it. The legacy 80-channel path
    remains independent of the unused delta block.
    """
    input_metadata(representation, n_features)
    stored = np.asarray(stored, dtype=np.float32)
    if (stored.ndim != 2 or stored.shape[1] != 3*n_features or
            not len(stored) or not np.isfinite(stored).all()):
        raise ValueError("Expected nonempty finite (T, 3*n_features) stored inputs")
    observed = stored[:, n_features:2*n_features]
    if not np.isin(observed, [0, 1]).all():
        raise ValueError("Stored observation mask must be binary")
    blocks = [stored[:, :n_features], 1-observed]
    if representation == TIME_AWARE:
        log_delta = stored[:, 2*n_features:]
        expected = np.log1p(elapsed_hours(observed))
        if not np.allclose(log_delta, expected, rtol=1e-6, atol=1e-7):
            raise ValueError("Stored elapsed-time features violate the hourly recurrence")
        blocks.append(log_delta)
    return np.concatenate(blocks, axis=1).astype(np.float32, copy=False)
