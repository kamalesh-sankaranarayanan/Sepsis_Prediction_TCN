"""Patient-level retrospective validation with fixed checkpoint thresholds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .run_ablations import create_model
from .study import ROOT, CachedPatients, metrics, predict, collate, sha256
from .representation import MISSINGNESS, TIME_AWARE


def utility_parts(labels, alerts):
    """Challenge observed, ideal and no-alert utilities on the scored prefix."""
    if not labels.any():
        return np.array([-.05 * alerts.sum(), 0., 0.])
    d = np.arange(len(labels)) - np.argmax(labels)
    positive = np.where(d <= 0, np.maximum(1 + d / 6, -.05), np.maximum(1 - d / 9, 0))
    negative = np.where((d > 0) & (d <= 9), -2 * d / 9, 0.)
    ideal = (d >= -6) & (d <= 9)
    return np.array([np.where(alerts, positive, negative).sum(),
                     np.where(ideal, positive, negative).sum(), negative.sum()])


def patient_row(labels, alerts):
    """A new episode starts on the first positive row of a consecutive run."""
    starts = np.flatnonzero(alerts & ~np.r_[False, alerts[:-1]])
    septic = bool(labels.any())
    onset = int(np.argmax(labels)) if septic else None
    # Label at first observed row is left-censored; it cannot establish lead time.
    eligible = septic and onset > 0
    valid = starts[(starts >= onset-6) & (starts <= onset)] if eligible else np.array([], dtype=int)
    early_false = int((starts < onset-6).sum()) if eligible else 0
    false = len(starts) if not septic else early_false
    observed, ideal, inaction = utility_parts(labels, alerts)
    return dict(hours=len(labels), septic=int(septic), alerted=int(bool(len(starts))),
                episodes=len(starts), valid_episodes=len(valid), false_episodes=false,
                eligible=int(eligible), warned=int(bool(len(valid))),
                lead=float(onset-valid[0]) if len(valid) else np.nan,
                left_censored=int(septic and onset == 0),
                utility_observed=observed, utility_ideal=ideal, utility_inaction=inaction)


def ratio(n, d):
    return float(n/d) if d else np.nan


def patient_metrics(rows, weights=None):
    w = np.ones(len(rows), dtype=int) if weights is None else weights
    total = lambda key: np.dot(w, rows[key].to_numpy())
    septic, alerted = rows.septic.to_numpy(), rows.alerted.to_numpy()
    detected = np.dot(w, septic*alerted)
    true_negative = np.dot(w, (1-septic)*(1-alerted))
    leads = np.repeat(rows.lead.to_numpy(), w)
    leads = leads[np.isfinite(leads)]
    return dict(patient_sensitivity=ratio(detected, total('septic')),
                patient_specificity=ratio(true_negative, w.sum()-total('septic')),
                patient_detection_rate=ratio(detected, total('septic')),
                alert_event_precision=ratio(total('valid_episodes'), total('episodes')),
                false_alarms_per_patient_day=ratio(24*total('false_episodes'), total('hours')),
                valid_warning_proportion=ratio(total('warned'), total('eligible')),
                valid_warning_proportion_all_septic=ratio(total('warned'), total('septic')),
                lead_median=float(np.median(leads)) if len(leads) else np.nan,
                lead_q1=float(np.percentile(leads, 25)) if len(leads) else np.nan,
                lead_q3=float(np.percentile(leads, 75)) if len(leads) else np.nan,
                normalized_prefix_utility=ratio(total('utility_observed')-total('utility_inaction'),
                                                total('utility_ideal')-total('utility_inaction')))


def patient_table(data, y, scores, threshold):
    rows, start = [], 0
    for pid, (_, labels) in zip(data.ids, data.items):
        stop = start + len(labels)
        actual = y[start:stop]
        if not np.array_equal(actual, labels.numpy()):
            raise ValueError(f'Label alignment failed for {pid}')
        rows.append(dict(patient_id=pid, **patient_row(actual, scores[start:stop] >= threshold)))
        start = stop
    if start != len(y):
        raise ValueError('Prediction length mismatch')
    return pd.DataFrame(rows)


class RankedHours:
    """Compute weighted AP/AUROC with tied scores grouped before integration."""
    def __init__(self, y, scores, ids, threshold):
        order = np.argsort(-scores, kind='stable')
        self.y = y[order].astype(bool)
        self.ids = ids[order]
        self.groups = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(y)-1]
        self.alerts = scores[order] >= threshold

    def evaluate(self, weights):
        w = weights[self.ids]
        pos = np.cumsum(w*self.y)[self.groups]
        neg = np.cumsum(w*~self.y)[self.groups]
        if not pos[-1] or not neg[-1]:
            return dict(ap=np.nan, auroc=np.nan, f1=np.nan)
        increments = np.diff(pos, prepend=0)
        precision = np.divide(pos, pos+neg, out=np.zeros_like(pos, dtype=float), where=pos+neg > 0)
        ap = np.dot(increments, precision)/pos[-1]
        auc = np.dot(np.diff(neg, prepend=0), pos + np.r_[0, pos[:-1]])/(2*pos[-1]*neg[-1])
        tp = np.sum(w*self.y*self.alerts)
        f1 = ratio(2*tp, np.sum(w*self.alerts)+pos[-1])
        return dict(ap=float(ap), auroc=float(auc), f1=f1)


def bootstrap(models, resamples, seed):
    rng = np.random.default_rng(seed)
    reference = next(iter(models.values()))[1].patient_id.to_numpy()
    if not all(np.array_equal(reference, rows.patient_id.to_numpy()) for _, rows in models.values()):
        raise ValueError('Paired bootstrap requires identical patient IDs and ordering')
    size = len(reference)
    result = {model: [] for model in models}
    for _ in range(resamples):
        counts = np.bincount(rng.integers(size, size=size), minlength=size)
        for name, (ranked, rows) in models.items():
            result[name].append({**ranked.evaluate(counts), **patient_metrics(rows, counts)})
    return {name: pd.DataFrame(rows) for name, rows in result.items()}


def interval(values):
    clean = np.asarray(values)[np.isfinite(values)]
    if not len(clean):
        return dict(lower=np.nan, upper=np.nan, valid_resamples=0)
    lo, hi = np.percentile(clean, [2.5, 97.5])
    return dict(lower=lo, upper=hi, valid_resamples=len(clean))


def specifications():
    final = ROOT/'experiments_final/final_20261130T055449279861Z'
    stage7 = ROOT/'experiments_stage7/stage7_20261208T123834990222Z'
    ablation = ROOT/'experiments_ablations/e0_e2_20261127T115540010630Z'
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    old = read(final/'selection_locked.json')['selected']
    specs = [('BCE_6ep_seed42', old, ROOT/old['checkpoint'].replace('\\', '/'))]
    for name in ('E0', 'E1', 'E2_restarted'):
        spec = read(ablation/name/'summary.json')
        specs.append((name, spec, ablation/name/'best.pt'))
    for seed, folder in [(42, 'long_training_20ep'), (43, 'long_training_seed43'), (44, 'long_training_seed44')]:
        spec = read(stage7/folder/'result.json')
        spec.update(representation=TIME_AWARE, architecture=spec['config']['architecture'], model_cfg=spec['config']['model_cfg'])
        specs.append((f'BCE_20ep_seed{seed}', spec, stage7/folder/'best.pt'))
    return specs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resamples', type=int, default=1000)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if any(sha256(args.data_root/'data/processed'/file) != sha256(ROOT/'data/processed'/file)
           for file in ('split_manifest.csv', 'preprocessing_config.json')):
        raise ValueError('Data manifest or preprocessing mismatch')
    args.output.mkdir(parents=True, exist_ok=False)
    from torch.utils.data import DataLoader
    data = {rep: CachedPatients(args.split, args.data_root, representation=rep) for rep in (MISSINGNESS, TIME_AWARE)}
    output, bootstrap_models = [], {}
    for name, spec, checkpoint in specifications():
        if sha256(checkpoint) != spec['checkpoint_sha256']:
            raise ValueError(f'Checkpoint checksum mismatch: {name}')
        cohort = data[spec['representation']]
        model = create_model(spec, spec['model_cfg'])
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        start = time.perf_counter()
        y, scores = predict(model, DataLoader(cohort, batch_size=64, collate_fn=collate))
        elapsed = time.perf_counter()-start
        threshold = spec['validation']['threshold']
        hourly = metrics(y, scores, threshold)
        if args.split == 'val' and (not np.isclose(hourly['auprc'], spec['validation']['auprc'], atol=1e-4) or hourly['hours'] != spec['validation']['hours']):
            raise ValueError(f'Validation reproduction mismatch {name}: {hourly}')
        rows = patient_table(cohort, y, scores, threshold)
        rows.to_csv(args.output/f'{name}_patients.csv', index=False)
        lengths = np.array([len(labels) for _, labels in cohort.items])
        np.savez_compressed(args.output/f'{name}_predictions.npz', y=y, score=scores, lengths=lengths, patient_ids=cohort.ids)
        report = dict(model=name, split=args.split, parameters=sum(p.numel() for p in model.parameters()),
                      inference_seconds=elapsed, patients=len(rows), septic_patients=int(rows.septic.sum()),
                      eligible_patients=int(rows.eligible.sum()), left_censored=int(rows.left_censored.sum()),
                      **hourly, **patient_metrics(rows))
        output.append(report)
        pd.DataFrame(output).to_csv(args.output/'patient_metrics.csv', index=False)
        print(json.dumps(report), flush=True)
        bootstrap_models[name] = (RankedHours(y, scores, np.repeat(np.arange(len(cohort)), lengths), threshold), rows)
    frames = bootstrap(bootstrap_models, args.resamples, 20261225)
    ci, paired = [], []
    point = {v['model']: v for v in output}
    for name, draws in frames.items():
        for key in draws:
            ci.append(dict(model=name, metric=key, estimate=point[name]['auprc' if key == 'ap' else key], **interval(draws[key])))
    for candidate, reference in [('BCE_20ep_seed42', 'BCE_6ep_seed42'), ('BCE_20ep_seed43', 'BCE_6ep_seed42'), ('E1', 'E0'), ('E2_restarted', 'E1')]:
        for key in frames[candidate]:
            col = 'auprc' if key == 'ap' else key
            paired.append(dict(candidate=candidate, reference=reference, metric=key,
                               estimate=point[candidate][col]-point[reference][col], **interval(frames[candidate][key]-frames[reference][key])))
    pd.DataFrame(ci).to_csv(args.output/'confidence_intervals.csv', index=False)
    pd.DataFrame(paired).to_csv(args.output/'paired_intervals.csv', index=False)
    (args.output/'patient_metrics.json').write_text(pd.DataFrame(output).to_json(orient='records', indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
