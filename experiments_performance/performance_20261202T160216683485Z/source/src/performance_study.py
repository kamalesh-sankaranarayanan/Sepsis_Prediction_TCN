"""Isolated validation-only performance study; never changes deployed model discovery."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import datetime as dt
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve, roc_curve
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .study import ROOT, MODEL_CFG, collate, metrics, best_f1_threshold, sha256, split_paths
from .representation import TIME_AWARE, model_inputs
from .models import TCN_ARCHITECTURE, ATTENTION_ARCHITECTURE
from .run_ablations import create_model, seed_all, dump

PREVIOUS = ROOT/'experiments_final/final_20261130T055449279861Z'
ABLATIONS = ROOT/'experiments_ablations/e0_e2_20261127T115540010630Z'
BASE = dict(loss='bce', weight=1., alpha=.75, gamma=2., sampling='natural', cap=72,
            lr=.001, weight_decay=.0001, model_cfg=MODEL_CFG,
            architecture=TCN_ARCHITECTURE, epochs=6, patience=2, batch_size=64)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class Cohort(Dataset):
    def __init__(self, split=None, source=None, cap=None):
        if source is None:
            if split not in ('train', 'val'):
                raise ValueError('This study does not load a test cohort')
            cfg = read(ROOT/'data/processed/preprocessing_config.json')
            ti = cfg['feature_names'].index('ICULOS')
            def load(path):
                with np.load(path, allow_pickle=False) as z:
                    x, y = z['X'], z['y'].astype(np.float32)
                    if len(x) != len(y) or not np.isin(y, [0, 1]).all():
                        raise ValueError(f'Invalid labels: {path}')
                    hours = x[:, ti]*cfg['training_stds'][ti]+cfg['training_means'][ti]
                    if not np.all(x[:, 40+ti] == 1) or not np.allclose(np.diff(hours), 1, atol=.001, rtol=0):
                        raise ValueError(f'Non-hourly record: {path}')
                    features = model_inputs(x, TIME_AWARE)
                return path.stem, (torch.from_numpy(features), torch.from_numpy(y))
            with ThreadPoolExecutor(max_workers=4) as pool:
                records = list(pool.map(load, split_paths(split)))
            self.ids = [pid for pid, _ in records]
            self.items = [item for _, item in records]
        else:
            self.ids = source.ids
            self.items = [(x[:cap], y[:cap]) for x, y in source.items]
        self.hours = sum(len(y) for _, y in self.items)
        self.positives = sum(int(y.sum()) for _, y in self.items)
        if not 0 < self.positives < self.hours:
            raise ValueError('Cohort requires both label classes')
        self.pos_weight = (self.hours-self.positives)/self.positives

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]
    def counts(self):
        return dict(patients=len(self), hours=self.hours, positive_hours=self.positives,
                    prevalence=self.positives/self.hours, longest=max(len(y) for _, y in self.items))


def loss_value(logits, labels, cfg, ratio):
    if cfg['loss'] == 'weighted_bce':
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=logits.new_tensor(cfg['weight']*ratio))
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    if cfg['loss'] == 'bce': return bce.mean()
    if cfg['loss'] != 'focal': raise ValueError('Unknown loss')
    alpha = torch.where(labels == 1, cfg['alpha'], 1-cfg['alpha'])
    return (alpha*(1-torch.exp(-bce)).pow(cfg['gamma'])*bce).mean()


def make_loader(data, cfg, seed=None):
    generator = torch.Generator().manual_seed(seed or 0)
    sampler = None
    if seed is not None and cfg['sampling'] == 'balanced_patients':
        positive = np.array([bool(y.any()) for _, y in data.items])
        counts = np.bincount(positive.astype(int), minlength=2)
        if not counts.all(): raise ValueError('Sampling requires both patient groups')
        weights = 1/counts[positive.astype(int)]
        sampler = WeightedRandomSampler(torch.as_tensor(weights), len(data), replacement=True, generator=generator)
    return DataLoader(data, batch_size=cfg['batch_size'], collate_fn=collate,
                      shuffle=seed is not None and sampler is None, sampler=sampler, generator=generator)


@torch.inference_mode()
def infer(model, data, cfg):
    model.eval()
    truth, score = [], []
    for x, y, mask in make_loader(data, cfg):
        device = next(model.parameters()).device
        logits = model(x.to(device), lengths=mask.sum(1).to(device)).cpu()
        truth.append(y[mask].numpy()); score.append(logits.sigmoid()[mask].numpy())
    y, p = np.concatenate(truth), np.concatenate(score)
    if len(y) != data.hours or not np.array_equal(y, np.concatenate([v.numpy() for _, v in data.items])):
        raise ValueError('Prediction alignment or padding failure')
    return y, p


def save_predictions(path, data, y, score):
    np.savez_compressed(path, y=y, score=score, patient_ids=data.ids,
                        lengths=np.array([len(v) for _, v in data.items]))


def operating_points(y, score):
    p, r, thresholds = precision_recall_curve(y, score)
    f = np.divide(2*p[:-1]*r[:-1], p[:-1]+r[:-1], out=np.zeros_like(thresholds), where=(p[:-1]+r[:-1]) > 0)
    rows = [dict(point='maximum_f1', **metrics(y, score, thresholds[int(np.argmax(f))]))]
    for target in (.3, .5, .7, .9):
        eligible = np.flatnonzero(r[:-1] >= target)
        # Max precision subject to recall target; maximum threshold on precision ties.
        best = eligible[np.flatnonzero(p[eligible] == p[eligible].max())[-1]]
        rows.append(dict(point=f'recall_at_least_{target:.1f}', **metrics(y, score, thresholds[best])))
    grid = np.unique(np.r_[np.linspace(0, 1, 101), np.quantile(score, np.linspace(0, 1, 101)), [v['threshold'] for v in rows]])
    # A compact operating-point table is sufficient; exact PR thresholds drive selection.
    return rows, grid


def protect():
    frozen = read(PREVIOUS/'preservation_hashes.json')
    for p, digest in frozen.items():
        if sha256(ROOT/p) != digest: raise ValueError(f'Original artifact changed: {p}')
    for folder in ('experiments_final', 'experiments_ablations', 'docs', 'src', 'tests', 'assets'):
        for path in (ROOT/folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                frozen[str(path.relative_to(ROOT))] = sha256(path)
    for name in ('app.py', 'pytest.ini'):
        frozen[name] = sha256(ROOT/name)
    return frozen


def verify_frozen(frozen):
    changed = [name for name, digest in frozen.items() if sha256(ROOT/name) != digest]
    if changed: raise ValueError(f'Protected files changed: {changed}')


def load_model(cfg, checkpoint, device='cpu'):
    model = create_model(dict(architecture=cfg['architecture'], representation=TIME_AWARE), cfg['model_cfg'])
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    return model.to(device)


def audit(out, train, val):
    old = read(PREVIOUS/'selection_locked.json')
    spec = old['selected']
    if old['selection_used_test'] is not False: raise ValueError('Invalid prior selection policy')
    checkpoint = ROOT/spec['checkpoint']
    if sha256(checkpoint) != spec['checkpoint_sha256']: raise ValueError('Checkpoint mismatch')
    model = load_model(BASE, checkpoint)
    y, score = infer(model, val, BASE)
    with np.load(checkpoint.parent/'validation_predictions.npz', allow_pickle=False) as z:
        if not np.array_equal(y, z['y']) or not np.allclose(score, z['score'], atol=1e-7, rtol=0):
            raise ValueError('Saved validation predictions do not reproduce')
    threshold = best_f1_threshold(y, score)
    vm = metrics(y, score, threshold)
    for key, value in spec['validation'].items():
        if not np.isclose(value, vm[key], atol=1e-7, rtol=0): raise ValueError(f'Metric mismatch: {key}')
    # Independent count formulas check classification metrics; rank sum checks AUROC.
    predicted = score >= threshold
    tp = int(np.sum(predicted & (y == 1))); fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1))); tn = int(np.sum(~predicted & (y == 0)))
    assert np.isclose(vm['f1'], 2*tp/(2*tp+fp+fn))
    assert np.isclose(vm['precision'], tp/(tp+fp)) and np.isclose(vm['recall'], tp/(tp+fn))
    ranks = pd.Series(score).rank(method='average').to_numpy()
    npos, nneg = int(y.sum()), int((y == 0).sum())
    auc = (ranks[y == 1].sum()-npos*(npos+1)/2)/(npos*nneg)
    precision, recall, _ = precision_recall_curve(y, score)
    ap = -np.sum(np.diff(recall)*precision[:-1])
    assert np.isclose(auc, vm['auroc']) and np.isclose(ap, vm['auprc'])
    tr_y, tr_score = infer(model, train, BASE)
    tm = metrics(tr_y, tr_score, threshold)
    sets = {s: {p.stem for p in split_paths(s)} for s in ('train', 'val', 'test')}
    assert not (sets['train'] & sets['val'] or sets['train'] & sets['test'] or sets['val'] & sets['test'])
    # Direct validation label correspondence to raw labels, not inferred from preprocessing.
    raw_paths = {p.stem: p for p in (ROOT/'data/raw').rglob('*.psv')}
    def check_raw(item):
        pid, (_, target) = item
        raw = pd.read_csv(raw_paths[pid], sep='|', usecols=['SepsisLabel'])['SepsisLabel'].to_numpy()
        if not np.array_equal(raw[:len(target)], target.numpy()): raise ValueError(f'Raw label mismatch {pid}')
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check_raw, zip(val.ids, val.items)))
    history = read(checkpoint.parent/'history.json')
    report = dict(validation=vm, training=tm, train_prevalence=train.positives/train.hours,
                  validation_prevalence=val.positives/val.hours,
                  split_counts={s: len(ids) for s, ids in sets.items()},
                  validation_raw_label_records_checked=len(val),
                  saved_validation_scores_reproduced=True, padding_excluded=True,
                  validation_only_threshold_reproduced=True, independent_auc=float(auc), independent_ap=float(ap),
                  train_minus_validation_ap=tm['auprc']-vm['auprc'],
                  fitting_assessment='Validation AP still rising at epoch 6; six-epoch budget may limit convergence. Training/validation gap is descriptive, not proof of under/overfitting.',
                  history=history, limitations='No new raw-feature correspondence audit; test metrics not consulted or recomputed for selection.')
    dump(out/'metric_audit.json', report)
    save_predictions(out/'reference_validation.npz', val, y, score)
    points, grid = operating_points(y, score)
    pd.DataFrame(points).to_csv(out/'reference_operating_points.csv', index=False)
    pd.DataFrame([metrics(y, score, float(t)) for t in grid]).to_csv(out/'reference_threshold_grid.csv', index=False)
    return report


def fit_candidate(out, name, cfg, train_full, val, seed, device):
    directory = out/name
    if (directory/'result.json').exists():
        result = read(directory/'result.json')
        if result['config'] != cfg or result['seed'] != seed or sha256(directory/'best.pt') != result['checkpoint_sha256']:
            raise ValueError('Completed candidate contract mismatch')
        return result
    directory.mkdir(exist_ok=True)
    dump(directory/'config.json', dict(config=cfg, seed=seed))
    train = Cohort(source=train_full, cap=cfg['cap'])
    seed_all(seed)
    model = create_model(dict(architecture=cfg['architecture'], representation=TIME_AWARE), cfg['model_cfg']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', patience=1, factor=.5)
    loader = make_loader(train, cfg, seed)
    history, best, stalled, start = [], None, 0, 1
    recovery = directory/'recovery.pt'
    if recovery.exists():
        state = torch.load(recovery, weights_only=False, map_location='cpu')
        if state['config'] != cfg or state['seed'] != seed: raise ValueError('Recovery contract mismatch')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); sched.load_state_dict(state['scheduler'])
        history, best, stalled, start = state['history'], state['best'], state['stalled'], state['epoch']+1
        random.setstate(state['random']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
        loader.generator.set_state(state['loader'])
        if device == 'cuda': torch.cuda.set_rng_state_all(state['cuda'])
    for epoch in range(start, cfg['epochs']+1):
        if stalled >= cfg['patience']: break
        model.train(); total = hours = 0; started = time.perf_counter()
        for x, y, mask in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            opt.zero_grad()
            loss = loss_value(model(x, lengths=mask.sum(1))[mask], y[mask], cfg, train.pos_weight)
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); opt.step()
            count = int(mask.sum()); total += float(loss.detach())*count; hours += count
        y, score = infer(model, val, cfg)
        vm = metrics(y, score, best_f1_threshold(y, score))
        row = dict(epoch=epoch, train_loss=total/hours, sampled_hours=hours, validation=vm,
                   lr=opt.param_groups[0]['lr'], seconds=time.perf_counter()-started)
        history.append(row); sched.step(vm['auprc'])
        if best is None or vm['auprc'] > best['validation']['auprc']:
            best = row; stalled = 0
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, directory/'best.pt')
            save_predictions(directory/'validation_predictions.npz', val, y, score)
        else: stalled += 1
        state = dict(config=cfg, seed=seed, epoch=epoch, model=model.state_dict(), optimizer=opt.state_dict(),
                     scheduler=sched.state_dict(), history=history, best=best, stalled=stalled,
                     random=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                     loader=loader.generator.get_state(), cuda=torch.cuda.get_rng_state_all() if device == 'cuda' else [])
        torch.save(state, directory/'recovery.tmp'); (directory/'recovery.tmp').replace(recovery)
        dump(directory/'history.json', history)
        print(f'{name} epoch {epoch}: validation AP={vm["auprc"]:.6f} F1={vm["f1"]:.6f} ({row["seconds"]:.1f}s)', flush=True)
    result = dict(name=name, config=cfg, seed=seed, validation=best['validation'], best_epoch=best['epoch'],
                  checkpoint=str((directory/'best.pt').relative_to(ROOT)), checkpoint_sha256=sha256(directory/'best.pt'),
                  training_cohort=train.counts(), validation_cohort=val.counts(), reused=False)
    dump(directory/'result.json', result)
    return result


def reused(out, name, cfg, checkpoint, val, seed=42):
    directory = out/name
    if (directory/'result.json').exists(): return read(directory/'result.json')
    directory.mkdir()
    model = load_model(cfg, checkpoint)
    y, score = infer(model, val, cfg)
    save_predictions(directory/'validation_predictions.npz', val, y, score)
    shutil.copyfile(checkpoint, directory/'best.pt')
    result = dict(name=name, config=cfg, seed=seed, validation=metrics(y, score, best_f1_threshold(y, score)),
                  checkpoint=str((directory/'best.pt').relative_to(ROOT)), checkpoint_sha256=sha256(directory/'best.pt'),
                  source_checkpoint=str(checkpoint.relative_to(ROOT)), reused=True)
    dump(directory/'result.json', result)
    return result


def winner(rows):
    return max(rows, key=lambda r: r['validation']['auprc'])


def summarize(out, stages, seeds, reference_seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    all_rows = [r for rows in stages.values() for r in rows]
    table = [dict(stage=stage, candidate=r['name'], **r['validation']) for stage, rows in stages.items() for r in rows]
    pd.DataFrame(table).to_csv(out/'validation_comparison.csv', index=False)
    summaries = {}
    for label, rows in [('candidate', seeds), ('original', reference_seeds)]:
        summaries[label] = {key: dict(mean=float(np.mean([r['validation'][key] for r in rows])),
                                      sample_sd=float(np.std([r['validation'][key] for r in rows], ddof=1)))
                            for key in ('auroc','auprc','precision','recall','f1')}
    dump(out/'multi_seed_summary.json', summaries)
    dump(out/'multi_seed_individual.json', dict(candidate=seeds, original=reference_seeds))
    best = seeds[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    operating = []
    for label, row in [('Original BCE', reference_seeds[0]), ('Candidate', best)]:
        path = ROOT/row['checkpoint']
        with np.load(path.parent/'validation_predictions.npz', allow_pickle=False) as z:
            y, score = z['y'], z['score']
        p, r, thresholds = precision_recall_curve(y, score)
        fpr, tpr, rt = roc_curve(y, score)
        pd.DataFrame(dict(precision=p[:-1], recall=r[:-1], threshold=thresholds)).to_csv(out/f'{label.split()[0].lower()}_pr.csv', index=False)
        pd.DataFrame(dict(fpr=fpr, tpr=tpr, threshold=rt)).to_csv(out/f'{label.split()[0].lower()}_roc.csv', index=False)
        axes[0].plot(r, p, label=f'{label}: AP {row["validation"]["auprc"]:.4f}')
        axes[1].plot(fpr, tpr, label=f'{label}: AUC {row["validation"]["auroc"]:.4f}')
        points, grid = operating_points(y, score)
        operating.extend([dict(model=label, **v) for v in points])
        pd.DataFrame([metrics(y, score, float(t)) for t in grid]).to_csv(out/f'{label.split()[0].lower()}_threshold_grid.csv', index=False)
    axes[0].axhline(float(y.mean()), color='grey', linestyle=':', label='Positive prevalence')
    axes[0].set(xlabel='Recall', ylabel='Precision', title='Validation precision–recall', ylim=(0,1))
    axes[1].plot([0,1],[0,1], linestyle=':', color='grey')
    axes[1].set(xlabel='False positive rate', ylabel='True positive rate', title='Validation ROC')
    for ax in axes: ax.legend(); ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(out/'validation_curves.png', dpi=180); plt.close(fig)
    pd.DataFrame(operating).to_csv(out/'operating_points.csv', index=False)
    with np.load(ROOT/best['checkpoint'].replace('best.pt','validation_predictions.npz'), allow_pickle=False) as z:
        points, _ = operating_points(z['y'], z['score'])
    fig, axes = plt.subplots(1, len(points), figsize=(18,4))
    for ax, point in zip(axes, points):
        mat = np.array([[point['tn'],point['fp']],[point['fn'],point['tp']]])
        ax.imshow(np.log1p(mat), cmap='Blues')
        for (i,j), value in np.ndenumerate(mat): ax.text(j,i,f'{value:,}',ha='center',va='center',bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
        ax.set(title=point['point'], xlabel='Predicted label', ylabel='Supplied label', xticks=[0,1], yticks=[0,1])
    fig.tight_layout(); fig.savefig(out/'confusion_matrices.png', dpi=160); plt.close(fig)
    def md(rows):
        return pd.DataFrame(rows).to_csv(index=False)
    improved = summaries['candidate']['auprc']['mean'] > summaries['original']['auprc']['mean']
    report = f'''# Controlled performance study

All selection and reported new performance use validation patients only. The historically examined test set was not used for this search and is not an untouched independent test set. Validation estimates are optimistic after adaptive search; fresh external confirmation is necessary. No deployed model or UI was changed.

## Metric audit and threshold analysis
See metric_audit.json. AP is sklearn average precision (step-weighted PR area), not trapezoidal PR area. Metrics use valid hours only, with >= threshold. Saved validation predictions were rerun and checked against processed labels and all 6,050 raw validation label sequences. Raw feature correspondence was not re-audited. Fixed manifest patient IDs are disjoint across train/validation/test. Primary prevalence is {read(out/'metric_audit.json')['validation_prevalence']:.6%}.

The original six-epoch validation AP continued rising; the training–validation gap is in the audit. This is insufficient to prove underfitting or overfitting. The longer-budget candidate tests convergence. All checkpoints and operating points use validation only. Recall-oriented thresholds maximize precision subject to recall >=30/50/70/90%; these operating points trade precision for recall and do not change AP or ROC-AUC. Full confusion counts are in operating_points.csv.

## Controlled stages
Losses share architecture, training prefix72, optimizer, seed42 and six-epoch/patience2 budget. Weighted losses use fixed fractions of TRAINING retained-hour negative/positive ratio. Balanced sampling resamples whole training patients with replacement, equalizing patients with/without any positive retained label; it does not balance hours or touch validation. No labels are rewritten.

Sequence experiments vary retained TRAINING prefixes (48/72/96/full), not the TCN's finite receptive field. Selection always scores the identical first72 validation rows using causal inference, including the 48-trained candidate at longer inference length. Thus this is a training-sequence-length study, not a claim that a 48-row model was evaluated on fewer/easier hours. Native-prefix metrics are supplementary and never used for ranking. Full inputs use existing causal preprocessing and actual record boundaries; no future inputs enter earlier predictions.

Hyperparameters use one-factor changes around the validation-selected loss/length configuration, not a Cartesian search. Attention off/on, learning rate, dropout, weight decay, channels, kernel size and training budget are each examined. The best seed42 candidate is locked before independent seeds43/44. No best seed is chosen.

## Validation comparison
```csv
{md(table)}
```

## Three-seed comparison
```json
{json.dumps(summaries, indent=2)}
```
Candidate mean validation AP exceeds original: {improved}. This is a descriptive observation, not a significance claim or guaranteed improvement in every metric. Seed42 participates in selection; the other seeds use the same repeatedly inspected validation cohort. The candidate checkpoint is `{best['checkpoint']}`; the primary threshold is {best['validation']['threshold']:.9f}. Production promotion is deliberately deferred.

## Reproduction
`python -B -m src.performance_study` starts a new isolated study. `python -B -m src.performance_study --resume {out.name}` resumes durable epoch states; completed candidates are reused. `--audit-only` stops after audit/threshold outputs. Use the recorded environment and source snapshot. Patient data and NPZ predictions remain local/Git-ignored. Protocol, candidate configs, histories, optimizer/RNG recovery states, predictions, curves, hashes and checkpoints are retained. Original 213 artifacts and the larger preservation manifest are verified before completion.
'''
    (out/'REPORT.md').write_text(report, encoding='utf-8')


def run(out, audit_only=False):
    torch.set_num_threads(4)
    frozen = read(out/'preservation.json')
    verify_frozen(frozen)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Loading full train and validation records; test predictions remain unopened', flush=True)
    train_full, val_full = Cohort('train'), Cohort('val')
    train, val = Cohort(source=train_full, cap=72), Cohort(source=val_full, cap=72)
    dump(out/'cohorts.json', dict(train_full=train_full.counts(), val_full=val_full.counts(), train72=train.counts(), val72=val.counts()))
    if not (out/'metric_audit.json').exists(): audit(out, train, val)
    print('Metric audit and validation threshold analysis complete', flush=True)
    if audit_only:
        verify_frozen(frozen); dump(out/'status.json', dict(status='audit_complete')); return
    stages = {}
    def fit(name, cfg, seed=42):
        return fit_candidate(out, name, cfg, train_full, val, seed, device)
    original = read(PREVIOUS/'selection_locked.json')['selected']
    bce = reused(out, 'reference_bce', copy.deepcopy(BASE), ROOT/original['checkpoint'], val)
    weighted_cfg = {**copy.deepcopy(BASE), 'loss':'weighted_bce'}
    focal_cfg = {**copy.deepcopy(BASE), 'loss':'focal'}
    weighted = reused(out, 'reference_weighted', weighted_cfg, ABLATIONS/'E1/best.pt', val)
    focal = reused(out, 'reference_focal', focal_cfg, PREVIOUS/'focal/best.pt', val)
    losses = [bce, weighted, focal]
    for factor in (.125, .25, .5):
        losses.append(fit(f'weight_{factor}', {**copy.deepcopy(weighted_cfg), 'weight':factor}))
    for alpha, gamma in ((.75,1.), (.5,2.)):
        losses.append(fit(f'focal_a{alpha}_g{gamma}', {**copy.deepcopy(focal_cfg), 'alpha':alpha, 'gamma':gamma}))
    losses.append(fit('balanced_patients', {**copy.deepcopy(BASE), 'sampling':'balanced_patients'}))
    stages['imbalance'] = losses; dump(out/'stages.json', stages)
    best_loss = winner(losses)
    lengths = [best_loss]
    for cap in (48,96,None):
        lengths.append(fit(f'length_{cap or "full"}', {**copy.deepcopy(best_loss['config']), 'cap':cap}))
    stages['sequence'] = lengths; dump(out/'stages.json', stages)
    native = []
    for row in lengths:
        data = Cohort(source=val_full, cap=row['config']['cap'])
        y, score = infer(load_model(row['config'], ROOT/row['checkpoint'], device), data, row['config'])
        native.append(dict(name=row['name'], counts=data.counts(), metrics=metrics(y,score,row['validation']['threshold']), used_for_selection=False))
    dump(out/'native_length_descriptive.json',native)
    anchor = winner(lengths); cfg = copy.deepcopy(anchor['config'])
    variants = [('lr_0003', {'lr':.0003}), ('decay_001', {'weight_decay':.001}),
                ('dropout_035', {'model_cfg':{**cfg['model_cfg'], 'dropout':.35}}),
                ('channels_96', {'model_cfg':{**cfg['model_cfg'], 'num_channels':[96]*4}}),
                ('kernel_5', {'model_cfg':{**cfg['model_cfg'], 'kernel_size':5}}),
                ('attention_on', {'architecture':ATTENTION_ARCHITECTURE}),
                ('longer_budget', {'epochs':12, 'patience':3})]
    hyper = [anchor]
    for name, change in variants:
        hyper.append(fit(name, {**copy.deepcopy(cfg), **change}))
    stages['hyperparameters'] = hyper; dump(out/'stages.json', stages)
    selected = winner(hyper)
    lock = dict(selected=selected, selection='validation AP on identical first72 rows', test_used=False,
                threshold_selection='validation maximum F1', independent_seeds=[43,44])
    if (out/'selection_locked.json').exists():
        if read(out/'selection_locked.json') != lock: raise ValueError('Selection changed after lock')
    else: dump(out/'selection_locked.json', lock)
    seeds = [selected]; references = [bce]
    for seed in (43,44):
        seeds.append(fit(f'selected_seed{seed}', copy.deepcopy(selected['config']), seed))
        references.append(reused(out,f'reference_seed{seed}',copy.deepcopy(BASE),PREVIOUS/f'seed_{seed}/best.pt',val,seed))
    summarize(out, stages, seeds, references)
    verify_frozen(frozen)
    dump(out/'status.json',dict(status='complete', protected_files_verified=len(frozen), original_213_unchanged=True,
                               test_evaluated=False, production_promoted=False))
    print(f'COMPLETE {out}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume'); parser.add_argument('--audit-only',action='store_true')
    args = parser.parse_args()
    base = ROOT/'experiments_performance'; base.mkdir(exist_ok=True)
    out = base/(args.resume or dt.datetime.now(dt.timezone.utc).strftime('performance_%Y%m%dT%H%M%S%fZ'))
    if out.resolve().parent != base.resolve(): parser.error('Invalid run name')
    if args.resume:
        if read(out/'status.json')['status'] == 'complete': parser.error('Study already complete')
    else:
        out.mkdir(); dump(out/'preservation.json',protect())
        source = out/'source'; source.mkdir()
        for folder in ('src','tests'):
            shutil.copytree(ROOT/folder,source/folder,ignore=shutil.ignore_patterns('__pycache__'))
        dump(out/'protocol.json',dict(base=BASE, seed=42, repeat_seeds=[43,44], primary_validation_cap=72,
                                     device='cuda' if torch.cuda.is_available() else 'cpu', torch=torch.__version__,
                                     sequence_policy='Training prefix length varied; common first72 validation inference',
                                     imbalance_weights=[.125,.25,.5,1], focal_pairs=[[.75,2],[.75,1],[.5,2]],
                                     search='Sequential one-factor validation-only; no test access; no production changes'))
    print(f'OUTPUT {out}',flush=True)
    dump(out/'status.json',dict(status='running'))
    try: run(out,args.audit_only)
    except BaseException as exc:
        dump(out/'status.json',dict(status='failed',error=repr(exc))); raise


if __name__ == '__main__': main()
