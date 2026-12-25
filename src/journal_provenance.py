"""Record immutable hashes and environment details for completed screenings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd
import sklearn
import torch

from .study import ROOT, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=ROOT/'journal_results')
    args = parser.parse_args()
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    sources = ('src/journal_training.py','src/journal_models.py','src/representation.py','src/study.py',
               'src/performance_study.py','src/models.py','src/run_ablations.py')
    paths = ('data/processed/split_manifest.csv','data/processed/preprocessing_config.json')
    for name in ('clinical','reference','baseline'):
        folder = args.results/'training'/name
        if not (folder/'result.json').exists():
            continue
        result = json.loads((folder/'result.json').read_text())
        if sha256(folder/'best.pt') != result['checkpoint_sha256']:
            raise ValueError(f'Checkpoint hash mismatch {name}')
        files = ['config.json','result.json','history.json','best.pt','validation_predictions.npz','smoke.json']
        if name == 'clinical':
            files.append('derived_preprocessing.json')
        source_context = folder/'source_context.json'
        if source_context.exists():
            implementation = json.loads(source_context.read_text())['git_commit']
        else:
            implementation = subprocess.check_output(['git','rev-parse','0b3777f'],cwd=ROOT,text=True).strip()
        source_hashes = {p:hashlib.sha256(subprocess.check_output(['git','show',f'{implementation}:{p}'],cwd=ROOT)).hexdigest()
                         for p in sources}
        report = dict(experiment_id=f'journal_{name}_seed{result["seed"]}', status='complete',
                      baseline_git_commit='13fefe4a67dfbefea0096bd7bb216c55b053f9cb',
                      recorded_git_commit=commit, implementation_git_commit=implementation, git_source_sha256=source_hashes,
                      dataset_hashes={p:sha256(ROOT/p) for p in paths}, files={p:sha256(folder/p) for p in files},
                      target='Original hourly SepsisLabel, first 72 available rows',
                      architecture={'clinical':'four residual TCN blocks, 130 derived/time-aware channels',
                                    'reference':'three causal Conv1D widths 128/256/512, dilations 1/2/4, kernel 3, dropout .3, cumulative max',
                                    'baseline':'four residual TCN blocks, 120 time-aware channels'}[name],
                      train_patients=28235, validation_patients=6050, train_hours=1039892, validation_hours=223640,
                      seed=result['seed'], common_training_config=result['config'],
                      selection='maximum validation AP, earliest epoch on ties; fixed maximizing validation F1 threshold',
                      validation_threshold=result['threshold'], checkpoint_sha256=result['checkpoint_sha256'],
                      fit_and_validation_seconds=result['training_seconds'], inference_seconds=result['inference_seconds'],
                      environment=dict(python=platform.python_version(), platform=platform.platform(),
                                       cpu=platform.processor(), logical_cpus=os.cpu_count(), training_threads=4,
                                       device='CPU', torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
                      notes='Clinical/reference training began before the workflow commit 0b3777f containing the executed training/model source; baseline was run after the aggregate comparison writer fix. Git blob hashes identify each implementation. Base configuration architecture field is inherited; actual model architecture is identified above.')
        (folder/'provenance.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
