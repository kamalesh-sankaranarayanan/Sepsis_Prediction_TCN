"""Targeted raw/cached/inference concordance using the unchanged data library."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, auc, precision_recall_curve

from .inference import prepare_patient
from .journal_inference import score_file
from .journal_models import clinical_inputs
from .representation import TIME_AWARE, model_inputs
from .study import ROOT, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = pd.read_csv(ROOT/'data/processed/split_manifest.csv')
    if manifest.patient_id.duplicated().any() or set(manifest.split) != {'train','val','test'}:
        raise ValueError('Invalid patient split manifest')
    config = json.loads((ROOT/'data/processed/preprocessing_config.json').read_text())
    stats = json.loads((args.experiment/'derived_preprocessing.json').read_text()) if (args.experiment/'derived_preprocessing.json').exists() else None
    with np.load(args.experiment/'validation_predictions.npz',allow_pickle=False) as z:
        pid_to_index = {pid:i for i,pid in enumerate(z['patient_ids'])}
        lengths = z['lengths']; offsets = np.r_[0,np.cumsum(lengths)]
        y, prediction = z['y'],z['score']
    checked = 0
    maximum_input_difference = maximum_score_difference = 0.
    candidates = pd.concat([manifest[(manifest.split=='val') & (manifest.sepsis_positive==v)].head(6) for v in (0,1)])
    for record in candidates.itertuples():
        raw = args.data_root/'data/raw'/record.relative_path
        content = raw.read_bytes()
        with np.load(args.data_root/'data/processed/val'/f'{record.patient_id}.npz', allow_pickle=False) as cache:
            stored, labels = cache['X'][:72], cache['y'][:72]
        cached = model_inputs(stored, TIME_AWARE)
        patient = prepare_patient(content, ROOT, representation=TIME_AWARE)
        if not np.array_equal(labels,patient.labels) or not np.allclose(cached,patient.inputs,atol=1e-6,rtol=1e-6):
            raise ValueError(f'Raw/cached preprocessing disagreement: {record.patient_id}')
        maximum_input_difference=max(maximum_input_difference,float(np.max(np.abs(cached-patient.inputs))))
        if stats:
            a,b = clinical_inputs(cached,config,stats),clinical_inputs(patient.inputs,config,stats)
            if not np.allclose(a,b,atol=1e-6,rtol=1e-6):
                raise ValueError('Derived inference preprocessing disagreement')
        index=pid_to_index[record.patient_id]
        score=score_file(content,args.experiment)['Model score'].to_numpy()
        expected=prediction[offsets[index]:offsets[index+1]]
        if not np.allclose(score,expected,atol=1e-6,rtol=1e-5):
            raise ValueError(f'Single-patient and batched predictions differ: {record.patient_id}')
        maximum_score_difference=max(maximum_score_difference,float(np.max(np.abs(score-expected))))
        checked+=1
    p,r,_=precision_recall_curve(y,prediction)
    report=dict(manifest_sha256=sha256(ROOT/'data/processed/split_manifest.csv'),
                preprocessing_sha256=sha256(ROOT/'data/processed/preprocessing_config.json'),
                patient_counts=manifest.groupby('split').size().to_dict(),
                raw_validation_patients_checked=checked, max_input_abs_difference=maximum_input_difference,
                max_score_abs_difference=maximum_score_difference,
                sklearn_average_precision=float(average_precision_score(y,prediction)),
                trapezoidal_pr_auc=float(auc(r,p)),
                no_patient_overlap=True, test_data_used=False)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
