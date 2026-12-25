"""Representative fixed-donor sensitivity for the frozen Stage 7 E1 checkpoint."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .journal_evaluation import specifications
from .practical_explanations import local_effects
from .representation import TIME_AWARE, model_inputs
from .run_ablations import create_model
from .study import ROOT, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    name, spec, checkpoint = next(row for row in specifications() if row[0] == 'BCE_20ep_seed43')
    if sha256(checkpoint) != spec['checkpoint_sha256']:
        raise ValueError('Frozen model checksum mismatch')
    validation = ROOT/'journal_results/validation'
    table = pd.read_csv(validation/f'{name}_patients.csv')
    selected = table[table.warned==1].iloc[0]
    with np.load(args.data_root/'data/processed/val'/f'{selected.patient_id}.npz',allow_pickle=False) as z:
        x, labels = model_inputs(z['X'][:72],TIME_AWARE),z['y'][:72]
    hour=int(np.argmax(labels)-selected.lead)
    records=pd.read_csv(ROOT/'data/processed/split_manifest.csv')
    for pid in sorted(records.loc[records.split=='train','patient_id']):
        with np.load(args.data_root/'data/processed/train'/f'{pid}.npz',allow_pickle=False) as z:
            if len(z['X']) >= 72:
                reference=model_inputs(z['X'][:72],TIME_AWARE)
                break
    else:
        raise ValueError('No training donor covers the selected prefix')
    model=create_model(spec,spec['model_cfg'])
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    effects=local_effects(model,x,reference,hour)
    names=json.loads((ROOT/'data/processed/preprocessing_config.json').read_text())['feature_names']
    effects.update(model=name,feature_names=names,selection='First manifest-ordered validation case with a valid warning; first 72-row manifest-ordered training donor',
                   caution='Single case and donor; score sensitivity, not causal attribution or SHAP')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'representative_feature_sensitivity.json').write_text(json.dumps(effects,indent=2),encoding='utf-8')
    values=np.asarray(effects['effects'])
    order=np.argsort(np.abs(values))[-12:]
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.barh(np.asarray(names)[order],values[order],color=np.where(values[order]>=0,'#307DA0','#B36737'))
    ax.axvline(0,color='#555555',lw=.8)
    ax.set(xlabel='Original score − training-donor replacement score',title='Representative E1 feature-trajectory sensitivity')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x',alpha=.2)
    for extension in ('png','pdf'):
        fig.savefig(args.output/f'representative_feature_sensitivity.{extension}',dpi=300,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
