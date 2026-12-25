"""Regenerate manuscript tables and figures from completed journal artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .journal_evaluation import RankedHours, bootstrap, interval, patient_metrics
from .study import ROOT


LABELS = dict(E0='E0: missingness', E1='E1: time-aware', E2_restarted='E2: attention',
              BCE_6ep_seed42='E1 BCE, 6 epochs', BCE_20ep_seed42='E1 BCE, seed 42',
              BCE_20ep_seed43='E1 BCE, seed 43', BCE_20ep_seed44='E1 BCE, seed 44',
              clinical='Clinical E1', reference='Reference-inspired TCN', baseline='Matched E1 rerun')
COLORS = dict(E0='#6B7280', E1='#307DA0', E2_restarted='#8C79A7', BCE_6ep_seed42='#566C91',
              BCE_20ep_seed42='#367D87', BCE_20ep_seed43='#153F63', BCE_20ep_seed44='#77A4B0',
              clinical='#36875C', reference='#B36737', baseline='#A53650')


def export(fig, directory, name):
    fig.savefig(directory/f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(directory/f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


def load_predictions(file, rows_file, threshold):
    with np.load(file, allow_pickle=False) as z:
        y, score, ids, lengths = z['y'], z['score'], z['patient_ids'], z['lengths']
    rows = pd.read_csv(rows_file)
    if not np.array_equal(ids, rows.patient_id.to_numpy()) or not np.array_equal(lengths, rows.hours):
        raise ValueError(f'Prediction/patient identity mismatch: {file}')
    return y, score, ids, lengths, rows, RankedHours(y, score, np.repeat(np.arange(len(ids)), lengths), threshold)


def render_figures(predictions, new_models, point, ci, paired, out, reference):
    focus = ['E0','E1','E2_restarted','BCE_6ep_seed42','BCE_20ep_seed43',*new_models]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for plot in ('pr', 'roc'):
        fig, ax = plt.subplots(figsize=(7, 5))
        for name in focus:
            y, score, *_ = predictions[name]
            p, r, _ = precision_recall_curve(y, score) if plot == 'pr' else roc_curve(y, score)
            x, v = (r, p) if plot == 'pr' else (p, r)
            key = 'auprc' if plot == 'pr' else 'auroc'
            ax.plot(x, v, label=f'{LABELS[name]} ({point.loc[name,key]:.3f})', color=COLORS[name], lw=1.5)
        if plot == 'pr':
            ax.axhline(reference[0].mean(), ls=':', color='gray', label='Positive-hour prevalence')
            ax.set(xlabel='Recall', ylabel='Precision', xlim=(0,1), ylim=(0,1))
        else:
            ax.plot([0,1],[0,1],ls=':',color='gray')
            ax.set(xlabel='False-positive rate', ylabel='True-positive rate', xlim=(0,1), ylim=(0,1))
        ax.legend(fontsize=8, frameon=False, loc='best'); ax.grid(alpha=.15)
        export(fig, out, f'{plot}_curves')
    fig, ax = plt.subplots(figsize=(7,4.5))
    subset = ci[(ci.metric=='ap') & ci.model.isin(focus)].set_index('model').loc[focus]
    for i,(name,row) in enumerate(subset.iterrows()):
        ax.plot([row.lower,row.upper],[i,i],color=COLORS[name],lw=2)
        ax.scatter(row.estimate,i,color=COLORS[name],s=38,zorder=3)
    ax.set(yticks=range(len(focus)),yticklabels=[LABELS[v] for v in focus],xlabel='Average precision (95% patient bootstrap CI)')
    ax.invert_yaxis(); ax.grid(axis='x',alpha=.2)
    export(fig,out,'ap_confidence_intervals')
    fig,ax=plt.subplots(figsize=(7,4.5))
    linear=json.loads((ROOT/'experiments_performance/performance_20261202T160216683485Z/baseline_comparison.json').read_text())
    values=[linear['auprc'], *point.loc[focus,'auprc'].tolist()]
    names=['Linear SGD (saved aggregate)', *[LABELS[v] for v in focus]]
    ax.barh(range(len(names)),values,color=['#A8ABB2', *[COLORS[v] for v in focus]])
    ax.set(yticks=range(len(names)),yticklabels=names,xlabel='Validation average precision')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    export(fig,out,'ap_comparison')
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    effects=paired[paired.metric=='ap'].reset_index(drop=True)
    for i,row in effects.iterrows():
        ax.plot([row.lower,row.upper],[i,i],color=COLORS[row.candidate],lw=2)
        ax.scatter(row.estimate,i,color=COLORS[row.candidate],s=32,zorder=3)
    ax.axvline(0,ls='--',color='#555555',lw=1)
    labels=[f'{LABELS[candidate]} − {LABELS[reference]}' for candidate,reference in zip(effects.candidate,effects.reference)]
    ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel='Paired AP difference (95% patient bootstrap CI)')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    export(fig,out,'paired_ap_confidence_intervals')
    fig,ax=plt.subplots(figsize=(7,4.5))
    burden = point.loc[focus,'false_alarms_per_patient_day']
    ax.barh(range(len(focus)),burden,color=[COLORS[v] for v in focus])
    ax.set(yticks=range(len(focus)),yticklabels=[LABELS[v] for v in focus],xlabel='False alert episodes per observed patient-day')
    ax.invert_yaxis(); ax.grid(axis='x',alpha=.2)
    export(fig,out,'false_alarm_burden')
    fig,ax=plt.subplots(figsize=(7,4.5))
    warning = ['BCE_6ep_seed42','BCE_20ep_seed43',*new_models]
    for name in warning:
        leads=predictions[name][4].lead.dropna().to_numpy()
        count=np.bincount(leads.astype(int),minlength=7)
        ax.plot(np.arange(7), count, marker='o', color=COLORS[name],label=f'{LABELS[name]} (n={len(leads)})')
    ax.set(xlabel='Hours before first positive dataset label',ylabel='Patients with valid warning',xticks=np.arange(7),ylim=(0,None))
    ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
    export(fig,out,'warning_lead_time')
    fig,ax=plt.subplots(figsize=(7,3.4))
    y,score,_,lengths,rows,_=reference
    i=int(np.flatnonzero(rows.warned.to_numpy())[0]); start=int(lengths[:i].sum()); stop=start+lengths[i]
    t=np.arange(lengths[i]); threshold=point.loc['BCE_20ep_seed43','threshold']
    ax.plot(t,score[start:stop],color=COLORS['BCE_20ep_seed43'],label='Hourly score')
    ax.axhline(threshold,ls='--',color='#B36737',label='Locked validation threshold')
    ax.axvline(int(np.argmax(y[start:stop])),ls=':',color='#444444',label='First positive label')
    ax.set(xlabel='Hour within observed prefix (zero-indexed)',ylabel='Model score')
    ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.2)
    export(fig,out,'representative_timeline')
    fig, ax = plt.subplots(figsize=(9,3.7))
    ax.axis('off')
    rows = [
        (0.79, 'E1: clinical (40) + missingness (40)\n+ elapsed (40)', '4 × causal residual blocks\nwidth 64', 'Hourly logit'),
        (0.49, 'Clinical: 120 + 5 relationships\n+ 5 validity flags', '4 × causal residual blocks\nwidth 64', 'Hourly logit'),
        (0.19, 'Reference: clinical (40) + missingness (40)\n+ elapsed (40)', 'Conv1D\n128 → 256 → 512', 'Causal max\n→ logit'),
    ]
    ax.text(.01,.98,'E1 / clinical feature / reference-inspired TCN',transform=ax.transAxes,weight='bold',fontsize=12)
    for y0, inputs, backbone, head in rows:
        for x0, width, content, color in [(0.01,.37,inputs,'#EAF2F6'),(.43,.33,backbone,'#E8EFEA'),(.81,.18,head,'#F8EDE2')]:
            ax.add_patch(plt.Rectangle((x0,y0-.1),width,.19,transform=ax.transAxes,fc=color,ec='#64748B',lw=.8))
            ax.text(x0+width/2,y0-.005,content,ha='center',va='center',fontsize=8,transform=ax.transAxes,wrap=True)
        for x1,x2 in [(.38,.43),(.76,.81)]:
            ax.annotate('',xy=(x2,y0),xytext=(x1,y0),xycoords=ax.transAxes,arrowprops={'arrowstyle':'->','color':'#64748B'})
    export(fig,out,'architecture_diagram')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=ROOT/'journal_results')
    parser.add_argument('--resamples', type=int, default=1000)
    parser.add_argument('--plots-only', action='store_true', help='Refresh figures without modifying locked result tables')
    args = parser.parse_args()
    base = args.results/'validation'
    out = args.results/'manuscript'
    out.mkdir(exist_ok=True)
    table = pd.read_csv(base/'patient_metrics.csv')
    ci = pd.read_csv(base/'confidence_intervals.csv')
    paired = pd.read_csv(base/'paired_intervals.csv')
    predictions = {}
    for row in table.itertuples():
        predictions[row.model] = load_predictions(base/f'{row.model}_predictions.npz', base/f'{row.model}_patients.csv', row.threshold)
    new_rows, new_models = [], []
    for model in ('baseline', 'clinical', 'reference'):
        folder = args.results/'training'/model
        if not (folder/'result.json').exists():
            continue
        result = json.loads((folder/'result.json').read_text())
        predictions[model] = load_predictions(folder/'validation_predictions.npz', folder/'patient_metrics.csv', result['threshold'])
        result.update(split='val', patients=len(predictions[model][2]))
        new_rows.append(result)
        new_models.append(model)
    combined = pd.concat([table, pd.DataFrame(new_rows)], ignore_index=True)
    if args.plots_only:
        point = pd.read_csv(out/'model_comparison.csv').set_index('model')
        ci = pd.read_csv(out/'confidence_intervals.csv')
        paired = pd.read_csv(out/'paired_comparisons.csv')
        render_figures(predictions, new_models, point, ci, paired, out, predictions['BCE_20ep_seed43'])
        return
    reference = predictions['BCE_20ep_seed43']
    for name, (y, _, ids, lengths, rows, _) in predictions.items():
        if not np.array_equal(ids, reference[2]) or not np.array_equal(y, reference[0]) or not np.array_equal(lengths, reference[3]):
            raise ValueError(f'Unmatched cohort: {name}')
        mask = combined.model == name
        combined.loc[mask, 'valid_warning_proportion_all_septic'] = patient_metrics(rows)['valid_warning_proportion_all_septic']
        combined.loc[mask, 'septic_patients'] = rows.septic.sum()
        combined.loc[mask, 'eligible_patients'] = rows.eligible.sum()
        combined.loc[mask, 'left_censored'] = rows.left_censored.sum()
        combined.loc[mask, 'patients_warned'] = rows.warned.sum()
        combined.loc[mask, 'episodes'] = rows.episodes.sum()
        combined.loc[mask, 'false_episodes'] = rows.false_episodes.sum()
    # Supplement the original intervals using exactly the same patient draws.
    rng = np.random.default_rng(20261225)
    all_warning = {name: [] for name in predictions}
    n = len(reference[2])
    for _ in range(args.resamples):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        for name, (_, _, _, _, rows, _) in predictions.items():
            denominator = np.dot(weights, rows.septic)
            all_warning[name].append(np.dot(weights, rows.warned)/denominator if denominator else np.nan)
    point = combined.set_index('model')
    metric = 'valid_warning_proportion_all_septic'
    ci = ci[ci.metric != metric]
    paired = paired[paired.metric != metric]
    extra = [dict(model=name, metric=metric, estimate=point.loc[name, metric], **interval(draws))
             for name, draws in all_warning.items()]
    ci = pd.concat([ci, pd.DataFrame(extra)], ignore_index=True)
    if new_models:
        anchor = 'baseline' if 'baseline' in new_models else 'BCE_20ep_seed43'
        names = list(dict.fromkeys([anchor, 'BCE_20ep_seed43', *new_models]))
        frames = bootstrap({name: (predictions[name][5], predictions[name][4]) for name in names}, args.resamples, 20261225)
        extra_ci, extra_pairs = [], []
        for name in new_models:
            for key in frames[name]:
                if key == metric:
                    continue
                col = 'auprc' if key == 'ap' else key
                extra_ci.append(dict(model=name, metric=key, estimate=point.loc[name, col], **interval(frames[name][key])))
        for name in new_models:
            if name == anchor:
                continue
            for key in frames[name]:
                col = 'auprc' if key == 'ap' else key
                extra_pairs.append(dict(candidate=name, reference=anchor, metric=key,
                                        estimate=point.loc[name, col]-point.loc[anchor, col],
                                        **interval(frames[name][key]-frames[anchor][key])))
        if anchor == 'baseline':
            for key in frames[anchor]:
                col = 'auprc' if key == 'ap' else key
                extra_pairs.append(dict(candidate=anchor, reference='BCE_20ep_seed43', metric=key,
                                        estimate=point.loc[anchor, col]-point.loc['BCE_20ep_seed43', col],
                                        **interval(frames[anchor][key]-frames['BCE_20ep_seed43'][key])))
        ci = pd.concat([ci, pd.DataFrame(extra_ci)], ignore_index=True)
        paired = pd.concat([paired, pd.DataFrame(extra_pairs)], ignore_index=True)
    for candidate, comparator in [('E1','E0'), ('E2_restarted','E1'), ('BCE_20ep_seed42','BCE_6ep_seed42'), ('BCE_20ep_seed43','BCE_6ep_seed42')]:
        row = dict(candidate=candidate, reference=comparator, metric=metric,
                   estimate=point.loc[candidate, metric]-point.loc[comparator, metric],
                   **interval(np.asarray(all_warning[candidate])-all_warning[comparator]))
        paired = pd.concat([paired, pd.DataFrame([row])], ignore_index=True)
    combined.drop(columns=['config'], errors='ignore').to_csv(out/'model_comparison.csv', index=False)
    combined.drop(columns=['config'], errors='ignore').to_json(out/'model_comparison.json', orient='records', indent=2)
    ci.to_csv(out/'confidence_intervals.csv', index=False)
    paired.to_csv(out/'paired_comparisons.csv', index=False)
    stage8 = ROOT/'experiments_stage8/stage8_20261210T000000Z/tables'
    dataset = pd.read_csv(stage8/'dataset_splits.csv')
    dataset['prefix_positive_patients'] = dataset.split.map(dict(train=1544, val=327, test=329))
    dataset['prefix_hours'] = dataset.split.map(dict(train=1039892, val=223640, test=222297))
    dataset['prefix_positive_hours'] = dataset.split.map(dict(train=14275, val=3029, test=3060))
    dataset['full_patient_prevalence'] = dataset.positive_patients/dataset.patients
    dataset['prefix_hour_prevalence'] = dataset.prefix_positive_hours/dataset.prefix_hours
    dataset.to_csv(out/'dataset_characteristics.csv', index=False)
    seeds = combined[combined.model.str.startswith('BCE_20ep_seed')].copy()
    columns = ['auprc','auroc','precision','recall','f1','patient_sensitivity','patient_specificity','valid_warning_proportion']
    seeds[['model', *columns]].to_csv(out/'three_seed_consistency.csv', index=False)
    seeds[columns].agg(['mean','std']).T.to_csv(out/'three_seed_summary.csv')
    combined[combined.model.isin(['E0','E1','E2_restarted'])].to_csv(out/'ablation.csv', index=False)
    architecture = pd.DataFrame([
        ('E0', 80, '4 residual blocks × 64', '3; powers of 2', '.2', 'Hourly linear'),
        ('E1 / BCE', 120, '4 residual blocks × 64', '3; powers of 2', '.2', 'Hourly linear'),
        ('E2', 120, 'E1 + causal temporal attention', '3; powers of 2', '.2', 'Hourly linear'),
        ('clinical', 130, '4 residual blocks × 64', '3; powers of 2', '.2', 'Hourly linear'),
        ('reference', 120, '3 conv layers: 128, 256, 512', '3; 1, 2, 4', '.3', 'Cumulative max + hourly linear')],
        columns=['model','input_channels','backbone','kernel; dilation','dropout','head'])
    architecture.to_csv(out/'model_architectures.csv', index=False)
    efficiency = []
    stage7 = ROOT/'experiments_stage7/stage7_20261208T123834990222Z'
    final = ROOT/'experiments_final/final_20261130T055449279861Z'
    ablation = ROOT/'experiments_ablations/e0_e2_20261127T115540010630Z'
    for name in combined.model:
        row = point.loc[name]
        if name in ('E0','E1','E2_restarted'):
            spec = json.loads((ablation/name/'summary.json').read_text())
            duration, best_epoch, epochs = spec['fit_and_validation_seconds'], spec['best_epoch'], spec['epochs_trained']
        elif name == 'BCE_6ep_seed42':
            spec = json.loads((final/'selection_locked.json').read_text())['selected']
            duration, best_epoch, epochs = spec['fit_and_validation_seconds'], spec['best_epoch'], spec['epochs_trained']
        elif name.startswith('BCE_20ep_seed'):
            folder = 'long_training_20ep' if name.endswith('42') else f'long_training_seed{name[-2:]}'
            history = json.loads((stage7/folder/'history.json').read_text())
            duration, best_epoch, epochs = sum(v['seconds'] for v in history), max(history, key=lambda v:v['validation']['auprc'])['epoch'], len(history)
        else:
            duration, best_epoch, epochs = row.training_seconds, row.best_epoch, row.epochs_trained
        efficiency.append(dict(model=name, parameters=int(row.parameters), best_epoch=int(best_epoch), epochs_trained=int(epochs),
                               fit_and_validation_seconds=duration, measured_inference_seconds=row.inference_seconds,
                               runtime_environment='current CPU' if name in new_models else 'historical training; current CPU inference'))
    pd.DataFrame(efficiency).to_csv(out/'computational_efficiency.csv', index=False)
    comparisons = [('E1','E0'),('E2_restarted','E1'),('BCE_20ep_seed43','BCE_6ep_seed42')]
    anchor = 'baseline' if 'baseline' in new_models else 'BCE_20ep_seed43'
    if anchor == 'baseline':
        comparisons.append((anchor,'BCE_20ep_seed43'))
    comparisons.extend((name,anchor) for name in new_models if name != anchor)
    changes = []
    for candidate, comparator in comparisons:
        ap, old_ap = point.loc[candidate,'auprc'], point.loc[comparator,'auprc']
        changes.append(dict(candidate=candidate, reference=comparator, candidate_ap=ap, reference_ap=old_ap,
                            absolute_ap_change=ap-old_ap, relative_ap_percent=100*(ap-old_ap)/old_ap))
    pd.DataFrame(changes).to_csv(out/'ap_changes.csv', index=False)
    linear=json.loads((ROOT/'experiments_performance/performance_20261202T160216683485Z/baseline_comparison.json').read_text())
    pd.DataFrame([{'model':'Linear logistic SGD','evidence':'saved aggregate, no checkpoint',**{key:linear[key] for key in ('auprc','auroc','precision','recall','f1','accuracy','hours','positive_hours')}}]).to_csv(out/'linear_baseline.csv',index=False)
    render_figures(predictions, new_models, point, ci, paired, out, reference)
    print(f'Manuscript artifacts written: {out}', flush=True)


if __name__ == '__main__':
    main()
