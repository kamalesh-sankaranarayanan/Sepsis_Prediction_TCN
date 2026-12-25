"""One retrospective test evaluation after validation selection is frozen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .journal_evaluation import RankedHours, bootstrap, interval, patient_table, patient_metrics, specifications
from .journal_models import ReferenceTCN
from .journal_training import Cohort, EnhancedCohort
from .models import TCN
from .performance_study import BASE, infer, save_predictions
from .run_ablations import create_model
from .study import ROOT, metrics, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--selection-lock', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resamples', type=int, default=1000)
    args = parser.parse_args()
    lock = json.loads(args.selection_lock.read_text())
    if lock.get('selection_used_test') is not False or not lock.get('historical_test_exploratory'):
        raise ValueError('Historical test requires a validation-only selection lock')
    if lock['recommended'] not in lock['models']:
        raise ValueError('Recommended model absent from frozen evaluation plan')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'selection_lock.json').write_bytes(args.selection_lock.read_bytes())
    for file in ('preprocessing_config.json','split_manifest.csv'):
        if sha256(args.data_root/'data/processed'/file) != sha256(ROOT/'data/processed'/file):
            raise ValueError('Dataset metadata mismatch')
    config = json.loads((ROOT/'data/processed/preprocessing_config.json').read_text())
    torch.set_num_threads(4)
    cohort = Cohort('test', args.data_root, config)
    if (len(cohort), cohort.hours) != (6051, 222297):
        raise ValueError('Unexpected historical test prefix cohort')
    historical = {name:(spec, path) for name,spec,path in specifications()}
    reports, models = [], {}
    for name, locked in lock['models'].items():
        if name in historical:
            spec, checkpoint = historical[name]
            model = create_model(spec, spec['model_cfg'])
            data, cfg = cohort, BASE
            if not np.isclose(locked['threshold'], spec['validation']['threshold'], rtol=0, atol=0):
                raise ValueError('Historical threshold changed')
        else:
            folder = ROOT/locked['directory']
            result = json.loads((folder/'result.json').read_text())
            if locked['threshold'] != result['threshold']:
                raise ValueError('Journal threshold changed')
            checkpoint, cfg = folder/'best.pt', result['config']
            data = cohort
            if name == 'clinical':
                stats = json.loads((folder/'derived_preprocessing.json').read_text())
                data = EnhancedCohort(cohort, config, stats)
            model = ReferenceTCN() if name == 'reference' else TCN(130 if name == 'clinical' else 120, **cfg['model_cfg'])
        if sha256(checkpoint) != locked['checkpoint_sha256']:
            raise ValueError(f'Unmatched locked checkpoint: {name}')
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        started = time.perf_counter()
        y, score = infer(model, data, cfg)
        inference_seconds = time.perf_counter()-started
        threshold = locked['threshold']
        patient = patient_table(data, y, score, threshold)
        patient.to_csv(args.output/f'{name}_patients.csv',index=False)
        save_predictions(args.output/f'{name}_predictions.npz', data, y, score)
        row = dict(model=name, split='historical_test_exploratory', inference_seconds=inference_seconds,
                   patients=len(patient), septic_patients=int(patient.septic.sum()),
                   eligible_patients=int(patient.eligible.sum()), patients_warned=int(patient.warned.sum()),
                   **metrics(y,score,threshold), **patient_metrics(patient))
        reports.append(row)
        lengths = np.array([len(labels) for _,labels in data.items])
        models[name] = RankedHours(y,score,np.repeat(np.arange(len(data)),lengths),threshold),patient
        pd.DataFrame(reports).to_csv(args.output/'model_comparison.csv',index=False)
        print(json.dumps(row),flush=True)
    frames = bootstrap(models,args.resamples,20261225)
    point = pd.DataFrame(reports).set_index('model')
    ci, paired = [], []
    for name, frame in frames.items():
        for key in frame:
            col = 'auprc' if key == 'ap' else key
            ci.append(dict(model=name,metric=key,estimate=point.loc[name,col],**interval(frame[key])))
    comparator = lock['comparison_reference']
    for name in frames:
        if name == comparator:
            continue
        for key in frames[name]:
            col = 'auprc' if key == 'ap' else key
            paired.append(dict(candidate=name,reference=comparator,metric=key,
                               estimate=point.loc[name,col]-point.loc[comparator,col],
                               **interval(frames[name][key]-frames[comparator][key])))
    pd.DataFrame(ci).to_csv(args.output/'confidence_intervals.csv',index=False)
    pd.DataFrame(paired).to_csv(args.output/'paired_comparisons.csv',index=False)
    pd.DataFrame(reports).to_json(args.output/'model_comparison.json',orient='records',indent=2)


if __name__ == '__main__':
    main()
