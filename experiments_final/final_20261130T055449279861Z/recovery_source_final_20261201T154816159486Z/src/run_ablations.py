"""Stage 4: isolated E0/E1/E2 comparison; freeze validation choices before test."""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .models import TCN, AttentionTCN, TCN_ARCHITECTURE, ATTENTION_ARCHITECTURE
from .representation import MISSINGNESS, TIME_AWARE, input_metadata
from .study import ROOT, MODEL_CFG, MAX_ROWS, CachedPatients, collate, metrics, predict, best_f1_threshold, sha256

MATRIX = [
    {"name": "E0", "representation": MISSINGNESS, "architecture": TCN_ARCHITECTURE},
    {"name": "E1", "representation": TIME_AWARE, "architecture": TCN_ARCHITECTURE},
    {"name": "E2", "representation": TIME_AWARE, "architecture": ATTENTION_ARCHITECTURE},
]
INCUMBENT = ROOT/"experiments/tcn_losses_20261029T154725515099Z"


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def protected_hashes():
    paths = []
    for name in ("models", "results", "logs", "figures", "experiments", "experiments_v2"):
        paths.extend(p for p in (ROOT/name).rglob("*") if p.is_file())
    paths.extend((ROOT/"data/processed").glob("*.json"))
    paths.extend([ROOT/"data/processed/split_manifest.csv", ROOT/"app.py"])
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(paths)}


class InputView(Dataset):
    """Share the verified 120-channel cache; E0 sees exactly its first 80."""
    def __init__(self, dataset, representation):
        self.dataset = dataset
        self.width = input_metadata(representation)["n_input"]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        x, y = self.dataset[i]
        return x[:, :self.width], y


def loader(dataset, representation, batch_size=64, seed=None):
    return DataLoader(InputView(dataset, representation), batch_size=batch_size,
                      collate_fn=collate, shuffle=seed is not None,
                      generator=None if seed is None else torch.Generator().manual_seed(seed))


def create_model(spec, model_cfg=MODEL_CFG):
    cls = AttentionTCN if spec["architecture"] == ATTENTION_ARCHITECTURE else TCN
    return cls(input_metadata(spec["representation"])["n_input"], **model_cfg)


def fit(spec, train, val, directory, *, seed=42, epochs=6, patience=2,
        batch_size=64, model_cfg=MODEL_CFG, loss_kind="weighted_bce"):
    resume_path = directory/"training_state.pt"
    resuming = resume_path.is_file()
    directory.mkdir(exist_ok=resuming)
    seed_all(seed)
    model = create_model(spec, model_cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=1, factor=.5)
    tr = loader(train, spec["representation"], batch_size, seed)
    vl = loader(val, spec["representation"], batch_size)
    history, best, stalled = [], None, 0
    started = time.perf_counter()
    training_seconds = 0.
    first_epoch = 1
    contract = {"spec": spec, "seed": seed, "epochs": epochs, "patience": patience,
                "batch_size": batch_size, "model_cfg": model_cfg, "loss": loss_kind}
    if resuming:
        # Only our own locally generated recovery state is loaded here.
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state["contract"] != contract:
            raise ValueError("Recovery training contract mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best, stalled = state["history"], state["best"], state["stalled"]
        training_seconds = state["training_seconds"]
        first_epoch = state["epoch"]+1
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        tr.generator.set_state(state["loader_rng"])
    for epoch in range(first_epoch, epochs+1):
        if stalled >= patience:
            break
        model.train()
        total = 0.
        epoch_start = time.perf_counter()
        for x, y, mask in tr:
            optimizer.zero_grad()
            logits = model(x, lengths=mask.sum(1))[mask]
            loss = training_loss(logits, y[mask], loss_kind, train.pos_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * int(mask.sum())
        epoch_seconds = time.perf_counter()-epoch_start
        training_seconds += epoch_seconds
        truth, score = predict(model, vl)
        vm = metrics(truth, score, best_f1_threshold(truth, score))
        row = {"epoch": epoch, "train_seconds": epoch_seconds, "train_loss": total/train.hours,
               "learning_rate": optimizer.param_groups[0]["lr"], "validation": vm}
        history.append(row)
        dump(directory/"history.json", history)
        scheduler.step(vm["auprc"])
        if best is None or vm["auprc"] > best["validation"]["auprc"]:
            best = row
            stalled = 0
            torch.save(model.state_dict(), directory/"best.pt")
            np.savez_compressed(directory/"validation_predictions.npz", y=truth, score=score)
        else:
            stalled += 1
        state = {"contract": contract, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "history": history, "best": best, "stalled": stalled,
                 "training_seconds": training_seconds, "epoch": epoch,
                 "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                 "torch_rng": torch.get_rng_state(), "loader_rng": tr.generator.get_state()}
        temporary = directory/"training_state.tmp"
        torch.save(state, temporary)
        temporary.replace(resume_path)
        print(f"{spec['name']} epoch {epoch}: validation AP={vm['auprc']:.6f}, F1={vm['f1']:.6f}, train={epoch_seconds:.1f}s", flush=True)
        if stalled >= patience:
            break
    result = {**spec, **input_metadata(spec["representation"]), "model_cfg": model_cfg,
              "seed": seed, "loss": loss_kind, "best_epoch": best["epoch"], "epochs_trained": len(history),
              "validation": best["validation"], "training_seconds": training_seconds,
              "fit_and_validation_seconds": time.perf_counter()-started,
              "parameters": sum(p.numel() for p in model.parameters()),
              "checkpoint": f"{directory.name}/best.pt", "checkpoint_sha256": sha256(directory/"best.pt")}
    dump(directory/"summary.json", result)
    return result


def training_loss(logits, labels, kind, pos_weight):
    if kind == "weighted_bce":
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=logits.new_tensor(pos_weight))
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if kind == "bce":
        return bce.mean()
    if kind == "focal":
        alpha = torch.where(labels == 1, .75, .25)
        return (alpha * (1-torch.exp(-bce)).pow(2) * bce).mean()
    raise ValueError(f"Unknown loss: {kind}")


def lock_selection(out, summaries, preprocessing_hash):
    """No test metrics accepted here. Stable E0/E1/E2 order breaks exact ties."""
    selected = max(summaries, key=lambda row: (row["validation"]["auprc"], row["validation"]["f1"]))
    lock = {"selected": selected["name"], "candidates": summaries,
            "selection_used_test": False, "preprocessing_sha256": preprocessing_hash,
            "locked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    path = out/"selection_locked.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(lock, stream, indent=2, allow_nan=False)
    return lock


@torch.inference_mode()
def latency(model, batch):
    """CPU forward-only seconds on one fixed validation batch, no IO/preprocessing."""
    x, _, mask = batch
    lengths = mask.sum(1)
    model.eval()
    for _ in range(3):
        model(x, lengths=lengths)
    times = []
    for _ in range(20):
        start = time.perf_counter()
        model(x, lengths=lengths)
        times.append(time.perf_counter()-start)
    return {"median_batch_seconds": float(np.median(times)), "p95_batch_seconds": float(np.percentile(times, 95)),
            "batch_patients": len(x), "padded_rows": x.shape[1], "valid_hours": int(mask.sum()),
            "warmups": 3, "repeats": 20, "scope": "CPU forward only; fixed first validation batch"}


def run(args, out):
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    preserved = protected_hashes()
    dump(out/"original_artifact_hashes.json", preserved)
    source = out/"source"
    source.mkdir()
    sources = list((ROOT/"src").glob("*.py")) + list((ROOT/"tests").glob("*.py"))
    for path in sources:
        target = source/path.relative_to(ROOT)
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(path.read_bytes())
    config = {"seed": args.seed, "epochs": args.epochs, "patience": args.patience,
              "threads": args.threads, "matrix": MATRIX, "model_cfg": MODEL_CFG,
              "max_rows": MAX_ROWS, "batch_size": 64, "optimizer": "Adam", "lr": .001,
              "weight_decay": .0001, "grad_clip": 1., "loss": "weighted_bce",
              "scheduler": "ReduceLROnPlateau validation AP, factor=.5, patience=1",
              "checkpoint_selection": "max validation AP; earliest epoch on ties",
              "model_selection": "max validation AP, then validation F1, then E0/E1/E2 order",
              "threshold_selection": "max validation F1; lowest threshold on ties",
              "test_policy": "evaluate all locked candidates descriptively, never select on test",
              "limitations": "single matched seed; historical test already examined; fresh external confirmation needed",
              "device": "cpu", "python": platform.python_version(),
              "versions": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas", "scikit-learn")},
              "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "working_tree": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
              "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
              "manifest_sha256": sha256(ROOT/"data/processed/split_manifest.csv"),
              "preprocessing_sha256": sha256(ROOT/"data/processed/preprocessing_config.json")}
    dump(out/"config.json", config)
    print(f"OUTPUT {out}", flush=True)
    print("Loading verified 120-channel train and validation prefixes", flush=True)
    train = CachedPatients("train", representation=TIME_AWARE)
    val = CachedPatients("val", representation=TIME_AWARE)
    dump(out/"cohort.json", {"train_patients": len(train), "validation_patients": len(val),
                             "train_hours": train.hours, "train_positive_hours": train.positives,
                             "pos_weight": train.pos_weight, "validation_hours": val.hours})
    summaries = []
    for spec in MATRIX:
        summaries.append(fit(spec, train, val, out/spec["name"], seed=args.seed,
                             epochs=args.epochs, patience=args.patience))
        dump(out/"validation_comparison.json", summaries)
    del train
    finish_evaluation(out, summaries, config, preserved, val, started)


def finish_evaluation(out, summaries, config, preserved, val, started):
    # Frozen incumbent is a reference, not a replacement for matched E0 training.
    incumbent = json.loads((INCUMBENT/"selection.json").read_text())
    incumbent_spec = {"name": "frozen_incumbent", "representation": MISSINGNESS,
                      "architecture": TCN_ARCHITECTURE, "checkpoint": str(INCUMBENT/incumbent["checkpoint"]),
                      "checkpoint_sha256": incumbent["checkpoint_sha256"],
                      "validation": incumbent["validation"], "model_cfg": incumbent["model_cfg"],
                      "training_seconds": 0., "note": "previously trained reference; threshold unchanged"}
    dump(out/"frozen_incumbent.json", incumbent_spec)
    lock = lock_selection(out, summaries, config["preprocessing_sha256"])
    lock_hash = sha256(out/"selection_locked.json")
    print(f"LOCKED {lock['selected']} using validation only; evaluating all frozen candidates on test", flush=True)
    test = CachedPatients("test", representation=TIME_AWARE)
    comparisons = []
    for spec in [*summaries, incumbent_spec]:
        path = out/spec["checkpoint"]
        if sha256(path) != spec["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint changed after selection")
        model = create_model(spec, spec["model_cfg"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        timing = latency(model, next(iter(loader(val, spec["representation"]))))
        start = time.perf_counter()
        truth, score = predict(model, loader(test, spec["representation"]))
        evaluation_seconds = time.perf_counter()-start
        result = {"name": spec["name"], "test": metrics(truth, score, spec["validation"]["threshold"]),
                  "inference": timing, "test_prediction_seconds": evaluation_seconds,
                  "training_seconds": spec["training_seconds"]}
        comparisons.append(result)
        np.savez_compressed(out/f"{spec['name']}_test_predictions.npz", y=truth, score=score,
                            patient_ids=np.array(test.ids), lengths=np.array([len(y) for _, y in test.items]))
        dump(out/"test_comparison.json", {"selected_by_validation": lock["selected"], "results": comparisons,
                                         "test_used_for_selection": False, "historical_test_previously_examined": True})
        print(f"{spec['name']} test: {json.dumps(result['test'])}", flush=True)
    if sha256(out/"selection_locked.json") != lock_hash or protected_hashes() != preserved:
        raise RuntimeError("Selection or protected artifact changed")
    dump(out/"status.json", {"status": "complete", "elapsed_seconds": time.perf_counter()-started,
                             "protected_files_verified": len(preserved), "original_artifacts_unchanged": True,
                             "selection_lock_sha256": lock_hash})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1:
        parser.error("epochs, patience and threads must be positive")
    out = ROOT/"experiments_ablations"/dt.datetime.now(dt.timezone.utc).strftime("e0_e2_%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    dump(out/"status.json", {"status": "running"})
    try:
        run(args, out)
    except BaseException as exc:
        dump(out/"status.json", {"status": "failed", "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
