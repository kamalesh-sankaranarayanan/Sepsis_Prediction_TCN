"""Freeze validation-only research selection before exploratory historical test evaluation."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .journal_evaluation import specifications
from .study import ROOT, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=ROOT/'journal_results')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    table = args.results/'manuscript/model_comparison.csv'
    intervals = args.results/'manuscript/paired_comparisons.csv'
    models = pd.read_csv(table).set_index('model')
    comparisons = pd.read_csv(intervals)
    frozen = 'BCE_20ep_seed43'
    anchor = 'baseline' if 'baseline' in models.index else frozen
    names = [name for name in (frozen,'BCE_6ep_seed42','baseline','clinical','reference') if name in models.index]
    highest = models.loc[names,'auprc'].idxmax()
    # The repeated E1 configuration has multi-seed historical evidence. Require
    # a positive paired lower confidence limit and higher point AP than the
    # strongest E1 checkpoint before promoting a single-seed new architecture.
    recommended = max((name for name in (frozen,anchor)),key=lambda name:models.loc[name,'auprc'])
    superior = comparisons[(comparisons.reference==anchor) & (comparisons.metric=='ap') & (comparisons.lower>0)]
    eligible = [name for name in ('clinical','reference') if name in models.index and name in set(superior.candidate)
                and models.loc[name,'auprc']>models.loc[recommended,'auprc']]
    if eligible:
        recommended = max(eligible,key=lambda name:models.loc[name,'auprc'])
    locked = {}
    historical = {name:(spec,path) for name,spec,path in specifications()}
    for name in names:
        if name in historical:
            spec, path = historical[name]
            threshold, digest = spec['validation']['threshold'], spec['checkpoint_sha256']
            info = dict(checkpoint=str(path.relative_to(ROOT)).replace('\\','/'))
        else:
            directory = args.results/'training'/name
            result = json.loads((directory/'result.json').read_text())
            threshold, digest = result['threshold'], result['checkpoint_sha256']
            path = directory/'best.pt'
            info = dict(directory=str(directory.resolve().relative_to(ROOT)).replace('\\','/'))
        if sha256(path) != digest:
            raise ValueError(f'Checkpoint mismatch: {name}')
        locked[name] = dict(**info,threshold=threshold,checkpoint_sha256=digest,validation_ap=float(models.loc[name,'auprc']))
    output = dict(recommended=recommended,highest_validation_ap=highest,comparison_reference=anchor,
                  selection_used_test=False,historical_test_exploratory=True,
                  selection_rule='Prefer highest-AP E1 checkpoint from established configuration; promote new architecture only with higher AP than E1 and paired 95% CI above zero against same-seed matched comparator.',
                  validation_table_sha256=sha256(table),paired_comparisons_sha256=sha256(intervals),models=locked)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(output,stream,indent=2)
    print(json.dumps(output,indent=2),flush=True)


if __name__ == '__main__':
    main()
