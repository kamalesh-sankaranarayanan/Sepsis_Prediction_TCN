"""Optional clinical relationships and an hourly causal reference-inspired TCN."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .models import CausalConv1d


FEATURES = ('shock_index', 'modified_shock_index', 'pulse_pressure', 'bun_creatinine', 'spo2_fio2')


def clinical_values(inputs, config):
    """Relationships from contemporaneously observed values, never imputed ones.

    Inputs are the existing 120-channel model representation; 1 means missing.
    FiO2 is represented as a fraction in the cached data (training mean .5245).
    Missing, stale or physically invalid pairs receive a separate validity flag.
    """
    x = np.asarray(inputs)
    if x.ndim != 2 or x.shape[1] != 120:
        raise ValueError('Expected 120-channel time-aware inputs')
    raw = x[:, :40] * np.asarray(config['training_stds']) + np.asarray(config['training_means'])
    names = config['feature_names']
    observed = x[:, 40:80] == 0
    pairs = [('HR', 'SBP'), ('HR', 'MAP'), ('SBP', 'DBP'), ('BUN', 'Creatinine'), ('O2Sat', 'FiO2')]
    values = np.zeros((len(x), len(pairs)), dtype=np.float32)
    valid = np.zeros_like(values, dtype=bool)
    for k, (a, b) in enumerate(pairs):
        i, j = names.index(a), names.index(b)
        num, den = raw[:, i], raw[:, j]
        mask = observed[:, i] & observed[:, j] & np.isfinite(num) & np.isfinite(den)
        mask &= (num > 0) & (den > 0)
        if k == 2:
            mask &= num >= den
            values[mask, k] = num[mask] - den[mask]
        else:
            # Guard invalid near-zero denominator without inventing a value.
            mask &= den > .001
            if k == 3:
                mask &= den >= .1
            if k == 4:
                mask &= (den >= .2) & (den <= 1.01) & (num <= 100.01)
                den = np.minimum(den, 1.)
            values[mask, k] = num[mask] / den[mask]
        valid[:, k] = mask
    return values, valid


def fit_clinical_stats(items, config):
    count = np.zeros(len(FEATURES), dtype=np.int64)
    total, squares = np.zeros(len(FEATURES)), np.zeros(len(FEATURES))
    for x, _ in items:
        values, valid = clinical_values(x.numpy(), config)
        count += valid.sum(axis=0)
        total += values.sum(axis=0, dtype=np.float64)
        squares += np.square(values, dtype=np.float64).sum(axis=0)
    if np.any(count == 0):
        raise ValueError('No valid training observations for a derived feature')
    mean = total/count
    std = np.sqrt(np.maximum(squares/count-mean**2, 1e-12))
    return dict(feature_names=list(FEATURES), valid_training_rows=count.tolist(), means=mean.tolist(), stds=std.tolist())


def clinical_inputs(inputs, config, stats):
    if tuple(stats['feature_names']) != FEATURES:
        raise ValueError('Derived feature order mismatch')
    values, valid = clinical_values(inputs, config)
    scaled = np.where(valid, (values-np.asarray(stats['means']))/np.asarray(stats['stds']), 0.)
    return np.concatenate((inputs, scaled, valid), axis=1).astype(np.float32)


class ReferenceTCN(nn.Module):
    """Table 6 widths and dilations with causal running max replacing global max."""
    def __init__(self, n_input=120):
        super().__init__()
        layers = []
        for width, dilation in zip((128, 256, 512), (1, 2, 4)):
            # Article does not specify TCN kernel width; use existing width 3.
            layers.extend([CausalConv1d(n_input, width, 3, dilation), nn.ReLU(), nn.Dropout(.3)])
            n_input = width
        self.convolutions = nn.Sequential(*layers)
        self.head = nn.Linear(512, 1)

    def forward(self, x, lengths=None):
        hidden = self.convolutions(x.transpose(1, 2))
        prefix_max = torch.cummax(hidden, dim=2).values
        return self.head(prefix_max.transpose(1, 2)).squeeze(-1)
