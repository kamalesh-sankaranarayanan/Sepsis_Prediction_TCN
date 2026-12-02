"""Bounded final study: loss comparison, explanations, horizons, seed repeats.

python -B -m src.complete_study
Creates new outputs; does not regenerate data or replace historical artifacts.
"""
import datetime as dt
import argparse
import json
import platform
import shutil
import sys
import time

import numpy as np
import torch

from .completion_data import Patients
from .practical_explanations import export_explanations
from .representation import TIME_AWARE
from .run_ablations import fit, loader, create_model, protected_hashes, dump
from .study import ROOT, MODEL_CFG, predict, metrics, sha256

ABLATION = ROOT/"experiments_ablations/e0_e2_20261127T115540010630Z"


def progress(out, stage, message):
    record = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(), "stage": stage, "message": message}
    with (out/"progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record)+"\n")
    print(f"{stage}: {message}", flush=True)


def locked_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Refusing to alter locked choice: {path}")
        return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def checkpoint_model(spec):
    path = ROOT/spec["checkpoint"]
    if sha256(path) != spec["checkpoint_sha256"]:
        raise ValueError("Checkpoint integrity mismatch")
    model = create_model(spec, spec["model_cfg"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def train_candidate(name, loss, seed, train, val, out):
    spec = {"name": name, "representation": TIME_AWARE, "architecture": "causal_tcn_v1"}
    attempts = [out/name] + sorted(out.glob(name+"_attempt*"))
    for attempt in attempts:
        if (attempt/"resolved_summary.json").exists():
            summary = json.loads((attempt/"resolved_summary.json").read_text())
            checkpoint_model(summary)
            progress(out, "reuse", f"Completed {name}: {attempt.name}")
            return summary
    directory = attempts[-1]
    if directory.exists() and not (directory/"training_state.pt").exists():
        directory = out/(name+f"_attempt{len(attempts)}")
        progress(out, "recovery", f"Preserving incomplete {attempts[-1].name}; restart {directory.name}")
    summary = fit(spec, train, val, directory, seed=seed, epochs=6, patience=2, loss_kind=loss)
    summary["checkpoint"] = str((out/summary["checkpoint"]).relative_to(ROOT))
    dump(directory/"resolved_summary.json", summary)
    return summary


def evaluate(spec, test, out, name):
    if (out/f"{name}_test_metrics.json").exists() and (out/f"{name}_test_predictions.npz").exists():
        progress(out, "reuse", f"Saved test evaluation: {name}")
        return json.loads((out/f"{name}_test_metrics.json").read_text())
    model = checkpoint_model(spec)
    truth, scores = predict(model, loader(test, TIME_AWARE))
    result = metrics(truth, scores, spec["validation"]["threshold"])
    np.savez_compressed(out/f"{name}_test_predictions.npz", y=truth, score=scores,
                        patient_ids=np.array(test.ids), lengths=np.array([len(y) for _, y in test.items]))
    dump(out/f"{name}_test_metrics.json", result)
    return result


def preservation():
    result = protected_hashes()
    # app.py is explicitly authorized to change in the later UI stage.
    result.pop("app.py", None)
    for path in ABLATION.rglob("*"):
        if path.is_file():
            result[str(path.relative_to(ROOT))] = sha256(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", help="Existing final run directory name")
    args = parser.parse_args()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("final_%Y%m%dT%H%M%S%fZ")
    base = (ROOT/"experiments_final").resolve()
    out = (base/(args.resume or stamp)).resolve()
    if out.parent != base:
        parser.error("Invalid final run name")
    if args.resume:
        if json.loads((out/"status.json").read_text())["status"] == "complete":
            parser.error("Study already complete")
        old = json.loads((out/"protocol.json").read_text())
        for name in ("models.py", "attention.py", "completion_data.py", "representation.py", "study.py"):
            if sha256(ROOT/"src"/name) != sha256(out/"source/src"/name):
                raise ValueError(f"Study dependency changed: {name}")
        frozen = json.loads((out/"preservation_hashes.json").read_text())
        if preservation() != frozen:
            raise ValueError("Protected artifacts changed")
    else:
        out.mkdir(parents=True, exist_ok=False)
        frozen = preservation()
        dump(out/"preservation_hashes.json", frozen)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    source = out/("recovery_source_"+stamp if args.resume else "source")
    source.mkdir()
    for path in list((ROOT/"src").glob("*.py"))+list((ROOT/"tests").glob("*.py"))+[ROOT/"app.py", ROOT/"pytest.ini"]:
        dest = source/path.relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, dest)
    config = {"command": "python -B -m src.complete_study", "executable": sys.executable,
              "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
              "cuda_available": torch.cuda.is_available(), "cuda_device_count": torch.cuda.device_count(),
              "device": "cpu", "threads": 4, "loss_architecture": "E1: 120-input causal TCN",
              "losses": ["weighted_bce", "bce", "focal"], "focal": {"alpha_positive": .75, "gamma": 2},
              "model_cfg": MODEL_CFG, "seeds": [42, 43, 44], "epochs": 6, "patience": 2,
              "optimizer": "Adam lr=.001 weight_decay=.0001 grad_clip=1", "batch_size": 64,
              "selection": "highest validation AP; then F1; then listed order", "threshold": "validation max F1, lowest tie",
              "horizons": [6, 12], "target": "first positive LABEL within next h hours; current label negative",
              "horizon_censoring": "exclude positive-at-first-row/nonmonotone; require event or full h-hour follow-up",
              "clinical_onset_warning": "challenge labels already shifted 6 hours before onset; not direct onset horizons",
              "max_input_rows": 72, "test_previously_examined": True,
              "preprocessing_sha256": sha256(ROOT/"data/processed/preprocessing_config.json"),
              "manifest_sha256": sha256(ROOT/"data/processed/split_manifest.csv"),
              "source_sha256": {str(p.relative_to(source)): sha256(p) for p in source.rglob("*") if p.is_file()}}
    if torch.cuda.is_available():
        raise RuntimeError("GPU detected: use an explicitly GPU-matched loss protocol instead of reusing CPU E1")
    if args.resume:
        dump(source/"recovery_protocol.json", {"command": f"python -B -m src.complete_study --resume {args.resume}", "implementation": config})
        config = old
    else:
        dump(out/"protocol.json", config)
    dump(out/"status.json", {"status": "running"})
    progress(out, "audit", f"OUTPUT {out}; reuse E0/E1/E2; CPU-only installation verified")
    try:
        train, val = Patients("train"), Patients("val")
        dump(out/"cohort.json", {"train": train.counts(), "validation": val.counts(), "pos_weight": train.pos_weight})
        prior = json.loads((ABLATION/"selection_locked.json").read_text())
        e1 = next(row for row in prior["candidates"] if row["name"] == "E1")
        e1 = {**e1, "name": "weighted_bce", "loss": "weighted_bce", "reused": True,
              "checkpoint": str((ABLATION/e1["checkpoint"]).relative_to(ROOT))}
        if config["preprocessing_sha256"] != prior["preprocessing_sha256"]:
            raise ValueError("Preprocessing changed")
        candidates = [e1]
        for kind in ("bce", "focal"):
            progress(out, "losses", f"Training only new E1/{kind}, seed 42")
            candidates.append(train_candidate(kind, kind, 42, train, val, out))
            dump(out/"loss_comparison.json", candidates)
        selected = max(candidates, key=lambda s: (s["validation"]["auprc"], s["validation"]["f1"]))
        locked_json(out/"selection_locked.json", {"selected": selected, "selection_used_test": False,
                                                  "preprocessing_sha256": config["preprocessing_sha256"]})
        progress(out, "losses", f"LOCKED {selected['loss']} on validation; loading test only now")
        test = Patients("test")
        if selected["loss"] == "weighted_bce":
            existing = json.loads((ABLATION/"test_comparison.json").read_text())
            test_metrics = next(row["test"] for row in existing["results"] if row["name"] == "E1")
            shutil.copyfile(ABLATION/"E1_test_predictions.npz", out/"selected_test_predictions.npz")
            dump(out/"selected_test_metrics.json", test_metrics)
            progress(out, "losses", "Reused exact selected E1 test evaluation; no second metric pass")
        else:
            test_metrics = evaluate(selected, test, out, "selected")
        dump(out/"selected_result.json", {"selection": selected, "test": test_metrics, "test_evaluation_reused": selected["loss"] == "weighted_bce"})
        model = checkpoint_model(selected)
        attention = next(row for row in prior["candidates"] if row["name"] == "E2")
        attention = {**attention, "checkpoint": str((ABLATION/attention["checkpoint"]).relative_to(ROOT))}
        names = json.loads((ROOT/"data/processed/preprocessing_config.json").read_text())["feature_names"]
        progress(out, "explain", "Grouped feature permutations; train-donor patient explanations; E2 attention")
        try:
            if (out/"explanation_summary.json").exists():
                explanation = json.loads((out/"explanation_summary.json").read_text())
            else:
                explanation = export_explanations(model, checkpoint_model(attention), train, test, out/"explanations", names)
            dump(out/"explanation_summary.json", explanation)
        except Exception as exc:
            dump(out/"explanation_failure.json", {"error": repr(exc)})
            progress(out, "explain", f"FAILED {exc!r}; continuing independent horizon/seed work")
        horizon_results = []
        for h in (6, 12):
            progress(out, "horizons", f"Constructing separate {h}-hour first-label target")
            tr, va, te = (Patients(split, h, data) for split, data in (("train", train), ("val", val), ("test", test)))
            counts = {"train": tr.counts(), "validation": va.counts(), "test": te.counts()}
            spec = train_candidate(f"horizon_{h}h", selected["loss"], 42, tr, va, out)
            locked_json(out/f"horizon_{h}h_locked.json", {"selection": spec, "cohort": counts, "test_used_for_selection": False})
            hm = evaluate(spec, te, out, f"horizon_{h}h")
            horizon_results.append({"horizon_hours": h, "cohort": counts, "test": hm, "selection": spec})
            dump(out/"horizon_results.json", horizon_results)
        seeds = [{"seed": 42, "validation": selected["validation"], "test": test_metrics, "checkpoint": selected["checkpoint"], "reused": True}]
        for seed in (43, 44):
            progress(out, "seeds", f"Independent selected-loss seed {seed}; no seed selection")
            spec = train_candidate(f"seed_{seed}", selected["loss"], seed, train, val, out)
            locked_json(out/f"seed_{seed}_locked.json", spec)
            sm = evaluate(spec, test, out, f"seed_{seed}")
            seeds.append({"seed": seed, "validation": spec["validation"], "test": sm, "checkpoint": spec["checkpoint"], "reused": False})
            dump(out/"seed_results.json", seeds)
        aggregate = {key: {"mean": float(np.mean([row["test"][key] for row in seeds])),
                           "std_ddof1": float(np.std([row["test"][key] for row in seeds], ddof=1))}
                     for key in ("auroc", "auprc", "precision", "recall", "f1")}
        dump(out/"seed_summary.json", {"seeds": [42, 43, 44], "test": aggregate, "seed_selection": False,
                                      "limitation": "seed42 participated in loss selection; conditional descriptive variability, not significance"})
        if preservation() != frozen:
            raise RuntimeError("Protected artifacts changed")
        dump(out/"status.json", {"status": "complete", "protected_files_verified": len(frozen),
                                 "explanations_complete": (out/"explanation_summary.json").exists()})
        progress(out, "complete", "Experiments finished; UI/report integration remains")
    except BaseException as exc:
        dump(out/"status.json", {"status": "failed", "error": repr(exc)})
        progress(out, "failed", repr(exc))
        raise


if __name__ == "__main__":
    main()
