"""Run predeclared matched clinical and reference-inspired screening experiments."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .journal_models import ReferenceTCN, clinical_inputs, fit_clinical_stats
from .journal_evaluation import patient_metrics, patient_table
from .models import TCN
from .performance_study import BASE, make_loader, loss_value, infer, save_predictions
from .representation import TIME_AWARE, model_inputs
from .run_ablations import seed_all
from .study import ROOT, MAX_ROWS, split_paths, sha256, metrics, best_f1_threshold, collate


class Cohort:
    def __init__(self, split, root, config):
        def load(path):
            with np.load(path, allow_pickle=False) as z:
                stored, labels = z['X'][:MAX_ROWS], z['y'][:MAX_ROWS].astype(np.float32)
                if len(stored) != len(labels) or not np.isin(labels, [0, 1]).all():
                    raise ValueError(f'Invalid label alignment {path}')
                hours = stored[:, 39]*config['training_stds'][39]+config['training_means'][39]
                if config['feature_names'][39] != 'ICULOS' or not np.allclose(np.diff(hours), 1, atol=.001):
                    raise ValueError(f'Non-hourly sequence {path}')
                return path.stem, (torch.from_numpy(model_inputs(stored, TIME_AWARE)), torch.from_numpy(labels))
        with ThreadPoolExecutor(max_workers=4) as pool:
            records = list(pool.map(load, split_paths(split, root)))
        self.ids, self.items = map(list, zip(*records))
        self.hours = sum(len(y) for _, y in self.items)
        self.positives = sum(int(y.sum()) for _, y in self.items)
        self.pos_weight = (self.hours-self.positives)/self.positives

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class EnhancedCohort:
    def __init__(self, source, config, stats):
        self.ids, self.hours, self.pos_weight = source.ids, source.hours, source.pos_weight
        self.items = [(torch.from_numpy(clinical_inputs(x.numpy(), config, stats)), y) for x, y in source.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def write_comparison(output):
    completed = []
    for name in ('baseline','clinical','reference'):
        result = output/name/'result.json'
        if result.exists():
            completed.append(json.loads(result.read_text()))
    if completed:
        pd.DataFrame(completed).to_csv(output/'comparison.csv', index=False)


def train_candidate(name, model, train, val, cfg, seed, directory):
    directory.mkdir(exist_ok=True)
    write_json(directory/'config.json', dict(seed=seed, config=cfg, candidate=name))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=1)
    loader = make_loader(train, cfg, seed)
    history, best, stalled, first = [], None, 0, 1
    recovery_path = directory/'recovery.pt'
    if recovery_path.exists():
        state = torch.load(recovery_path, map_location='cpu', weights_only=False)
        if state['config'] != cfg or state['seed'] != seed:
            raise ValueError('Recovery configuration mismatch')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']); loader.generator.set_state(state['loader'])
        torch.set_rng_state(state['torch']); np.random.set_state(state['numpy']); random.setstate(state['random'])
        history, best, stalled, first = state['history'], state['best'], state['stalled'], state['epoch']+1
    for epoch in range(first, cfg['epochs']+1):
        if stalled >= cfg['patience']:
            break
        started = time.perf_counter()
        model.train()
        total_loss = hours = 0
        for x, y, mask in loader:
            optimizer.zero_grad()
            loss = loss_value(model(x, lengths=mask.sum(1))[mask], y[mask], cfg, train.pos_weight)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            count = int(mask.sum())
            total_loss += float(loss.detach())*count
            hours += count
        validation_start = time.perf_counter()
        y, scores = infer(model, val, cfg)
        vm = metrics(y, scores, best_f1_threshold(y, scores))
        row = dict(epoch=epoch, train_loss=total_loss/hours, sampled_hours=hours,
                   validation=vm, lr=optimizer.param_groups[0]['lr'], seconds=time.perf_counter()-started,
                   inference_seconds=time.perf_counter()-validation_start)
        history.append(row)
        scheduler.step(vm['auprc'])
        if best is None or vm['auprc'] > best['validation']['auprc']:
            best, stalled = row, 0
            torch.save(model.state_dict(), directory/'best.pt')
            save_predictions(directory/'validation_predictions.npz', val, y, scores)
        else:
            stalled += 1
        state = dict(config=cfg, seed=seed, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), history=history, best=best, stalled=stalled,
                     torch=torch.get_rng_state(), numpy=np.random.get_state(), random=random.getstate(), loader=loader.generator.get_state())
        torch.save(state, directory/'recovery.tmp')
        (directory/'recovery.tmp').replace(recovery_path)
        write_json(directory/'history.json', history)
        print(f'{name} epoch {epoch}: AP={vm["auprc"]:.6f}, F1={vm["f1"]:.6f}, {row["seconds"]:.1f} seconds', flush=True)
    model.load_state_dict(torch.load(directory/'best.pt', weights_only=True))
    started = time.perf_counter()
    y, scores = infer(model, val, cfg)
    duration = time.perf_counter()-started
    rows = patient_table(val, y, scores, best['validation']['threshold'])
    rows.to_csv(directory/'patient_metrics.csv', index=False)
    result = dict(model=name, seed=seed, config=cfg, best_epoch=best['epoch'],
                  epochs_trained=len(history), parameters=sum(p.numel() for p in model.parameters()),
                  training_seconds=sum(row['seconds'] for row in history), inference_seconds=duration,
                  checkpoint_sha256=sha256(directory/'best.pt'), **best['validation'], **patient_metrics(rows))
    write_json(directory/'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--models', nargs='+', choices=['baseline', 'clinical', 'reference'], default=['clinical', 'reference'])
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = {**BASE, 'epochs': args.epochs, 'patience': 3}
    args.output.mkdir(parents=True, exist_ok=True)
    for file in ('split_manifest.csv', 'preprocessing_config.json'):
        if sha256(args.data_root/'data/processed'/file) != sha256(ROOT/'data/processed'/file):
            raise ValueError(f'Data metadata mismatch: {file}')
    config = json.loads((ROOT/'data/processed/preprocessing_config.json').read_text())
    print('Loading training and validation cohorts', flush=True)
    train, val = Cohort('train', args.data_root, config), Cohort('val', args.data_root, config)
    if (len(train), len(val), train.hours, val.hours) != (28235, 6050, 1039892, 223640):
        raise ValueError('Cohort differs from Stage 7')
    print('Matched cohorts loaded', flush=True)
    for name in args.models:
        directory = args.output/name
        directory.mkdir(exist_ok=True)
        if (directory/'result.json').exists():
            result = json.loads((directory/'result.json').read_text())
            if result['config'] != cfg or result['seed'] != args.seed or sha256(directory/'best.pt') != result['checkpoint_sha256']:
                raise ValueError('Completed experiment mismatch')
            continue
        if not (directory/'source_context.json').exists():
            commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
            write_json(directory/'source_context.json', dict(git_commit=commit, training_source_sha256=sha256(Path(__file__))))
        seed_all(args.seed)
        if name == 'clinical':
            stats = fit_clinical_stats(train.items, config)
            write_json(directory/'derived_preprocessing.json', stats)
            training, validation = EnhancedCohort(train, config, stats), EnhancedCohort(val, config, stats)
            model = TCN(130, **cfg['model_cfg'])
        else:
            training, validation = train, val
            model = ReferenceTCN() if name == 'reference' else TCN(120, **cfg['model_cfg'])
        # Forward/backward smoke test with a small batch and no optimizer step.
        smoke = next(iter(DataLoader(training, batch_size=16, collate_fn=collate)))
        x, y, mask = smoke
        start = time.perf_counter()
        loss = loss_value(model(x, lengths=mask.sum(1))[mask], y[mask], cfg, training.pos_weight)
        loss.backward()
        if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
            raise ValueError('Smoke test failed')
        seconds = time.perf_counter()-start
        write_json(directory/'smoke.json', dict(loss=float(loss.detach()), seconds=seconds, patients=16))
        print(f'{name} smoke passed; batch {seconds:.3f}s', flush=True)
        # Reinitialize after smoke test so no RNG or gradient state affects the matched run.
        seed_all(args.seed)
        model = ReferenceTCN() if name == 'reference' else TCN(130 if name == 'clinical' else 120, **cfg['model_cfg'])
        train_candidate(name, model, training, validation, cfg, args.seed, directory)
        write_comparison(args.output)
        del training, validation, model
    write_comparison(args.output)


if __name__ == '__main__':
    main()
