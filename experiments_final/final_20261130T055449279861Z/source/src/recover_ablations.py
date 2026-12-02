"""Recover pre-test ablations: reuse completed fits; preserve/restart partial fits."""
import argparse
import datetime as dt
import json
import time
from pathlib import Path

import torch

from .run_ablations import (MATRIX, dump, fit, finish_evaluation, protected_hashes)
from .representation import TIME_AWARE
from .study import ROOT, CachedPatients, sha256


def verify_recovery(out):
    if (out/"selection_locked.json").exists() or (out/"test_comparison.json").exists():
        raise ValueError("Recovery is only allowed before test selection is locked")
    config = json.loads((out/"config.json").read_text())
    preserved = json.loads((out/"original_artifact_hashes.json").read_text())
    if protected_hashes() != preserved:
        raise ValueError("Protected artifacts changed since original run")
    for name in ("src/models.py", "src/attention.py", "src/study.py", "src/representation.py"):
        if sha256(ROOT/name) != config["source_sha256"][str(Path(name))]:
            raise ValueError(f"Training dependency changed: {name}")
    if config["matrix"] != MATRIX:
        raise ValueError("Candidate matrix changed")
    summaries = {}
    for spec in MATRIX:
        path = out/spec["name"]/"summary.json"
        if path.exists():
            row = json.loads(path.read_text())
            if sha256(out/row["checkpoint"]) != row["checkpoint_sha256"]:
                raise ValueError("Completed checkpoint changed")
            summaries[spec["name"]] = row
    return config, preserved, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    args = parser.parse_args()
    base = (ROOT/"experiments_ablations").resolve()
    out = (base/args.run_name).resolve()
    if out.parent != base or not out.is_dir():
        parser.error("run_name must identify an existing direct child of experiments_ablations")
    config, preserved, completed = verify_recovery(out)
    # Exclusive file prevents a second recovery process from launching.
    with (out/"recovery_started.json").open("x", encoding="utf-8") as stream:
        json.dump({"started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                   "reason": "Original process absent; partial fit has no optimizer/RNG resume state",
                   "reuse": list(completed), "restart_from_original_seed": [s["name"] for s in MATRIX if s["name"] not in completed],
                   "original_status": json.loads((out/"status.json").read_text())}, stream, indent=2)
    recovery_source = out/"recovery_source"
    recovery_source.mkdir()
    for name in ("run_ablations.py", "recover_ablations.py"):
        (recovery_source/name).write_bytes((ROOT/"src"/name).read_bytes())
    started = time.perf_counter()
    torch.set_num_threads(config["threads"])
    dump(out/"status.json", {"status": "recovering", "completed_candidates_reused": list(completed)})
    try:
        print("Loading train/validation; reusing completed candidates " + ", ".join(completed), flush=True)
        train = CachedPatients("train", representation=TIME_AWARE)
        val = CachedPatients("val", representation=TIME_AWARE)
        summaries = []
        for spec in MATRIX:
            if spec["name"] in completed:
                summaries.append(completed[spec["name"]])
            else:
                summaries.append(fit(spec, train, val, out/(spec["name"]+"_restarted"),
                                     seed=config["seed"], epochs=config["epochs"],
                                     patience=config["patience"], batch_size=config["batch_size"],
                                     model_cfg=config["model_cfg"]))
        dump(out/"recovered_validation_comparison.json", summaries)
        del train
        finish_evaluation(out, summaries, config, preserved, val, started)
        print("RECOVERY COMPLETE", flush=True)
    except BaseException as exc:
        dump(out/"status.json", {"status": "recovery_failed", "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
