"""Stage 2 representation checks; no fitting or artifact regeneration."""
import io
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.inference import load_model, prepare_patient, preprocessing_sha256, read_statistics, score_patient
from src.models import TCN
from src.representation import MISSINGNESS, TIME_AWARE, elapsed_hours, input_metadata, model_inputs
from src.study import ROOT, CachedPatients, collate, sha256
from tests.synthetic_data import synthetic_patient_bytes


def test_elapsed_leading_never_observed_and_patient_reset():
    observed = np.array([[0, 0, 1], [0, 0, 1], [1, 0, 1], [0, 0, 1], [0, 0, 1]])
    expected = np.array([[1, 1, 0], [2, 2, 0], [0, 3, 0], [1, 4, 0], [2, 5, 0]])
    np.testing.assert_array_equal(elapsed_hours(observed), expected)
    np.testing.assert_array_equal(elapsed_hours(np.zeros((1, 3))), [[1, 1, 1]])
    # Compare against the inherited last-seen algorithm on longer random stays.
    observed = np.random.default_rng(42).integers(0, 2, (400, 40)).astype(bool)
    last_seen = np.full(40, -1)
    reference = np.zeros((400, 40), dtype=np.float32)
    for t, row in enumerate(observed):
        reference[t] = np.where(row, 0, np.where(last_seen >= 0, t-last_seen, t+1))
        last_seen[row] = t
    np.testing.assert_array_equal(elapsed_hours(observed), reference)


def test_input_contract_and_corruption_rejection():
    observed = np.array([[0, 1], [1, 0]], dtype=np.float32)
    stored = np.concatenate([np.ones((2, 2)), observed, np.log1p(elapsed_hours(observed))], axis=1)
    before = stored.copy()
    adapted = model_inputs(stored, TIME_AWARE, 2)
    np.testing.assert_array_equal(adapted[:, 2:4], 1-observed)
    np.testing.assert_array_equal(adapted[:, 4:], stored[:, 4:].astype(np.float32))
    np.testing.assert_array_equal(stored, before)
    assert adapted.dtype == np.float32
    with pytest.raises(ValueError, match="Unknown"):
        model_inputs(stored, "typo", 2)
    stored[0, 4] = 0
    with pytest.raises(ValueError, match="recurrence"):
        model_inputs(stored, TIME_AWARE, 2)
    stored[0, 2] = .5
    with pytest.raises(ValueError, match="binary"):
        model_inputs(stored, MISSINGNESS, 2)


@pytest.mark.parametrize("split", ["train", "val", "test"])
@pytest.mark.skipif(not list((ROOT/"data/raw/training").glob("training_set*/*.psv")), reason="requires optional PhysioNet raw dataset")
def test_real_raw_processed_prefix_and_both_dataset_paths(split, monkeypatch):
    from src import sequence_builder
    manifest = pd.read_csv(ROOT/"data/processed/split_manifest.csv")
    ids = manifest.loc[manifest.split == split, "patient_id"].sort_values().iloc[:2]
    for pid in ids:
        raw = next((ROOT/"data/raw/training").glob(f"training_set*/{pid}.psv"))
        path = ROOT/"data/processed"/split/f"{pid}.npz"
        content = raw.read_bytes()
        prepared = prepare_patient(content, representation=TIME_AWARE)
        legacy = prepare_patient(content)
        with np.load(path, allow_pickle=False) as z:
            expected = model_inputs(z["X"][:72], TIME_AWARE)
            np.testing.assert_array_equal(z["observed"][:72].copy(), 1-expected[:, 40:80])
            np.testing.assert_array_equal(prepared.labels, z["y"][:72])
        np.testing.assert_array_equal(prepared.inputs, expected)
        np.testing.assert_array_equal(prepared.inputs[:, :80], legacy.inputs)
        monkeypatch.setattr(sequence_builder, "_get_split_paths", lambda split: [path])
        x, y, length = sequence_builder.SepsisDatasetTimeAware(split, 72)[0]
        np.testing.assert_array_equal(x.numpy(), expected)
        assert length == len(prepared.inputs)
        frame = pd.read_csv(io.BytesIO(content), sep="|")
        prefix = prepare_patient(frame.iloc[:7].to_csv(index=False).encode(), representation=TIME_AWARE)
        np.testing.assert_array_equal(prefix.inputs, prepared.inputs[:7])


def test_inference_leading_gaps_prefix_causality_and_labels():
    names, means, scales = read_statistics()
    values = np.full((80, 40), np.nan)
    values[:, names.index("ICULOS")] = np.arange(10, 90)
    values[2, 0] = means[0]+scales[0]
    frame = pd.DataFrame(values, columns=names)
    prepared = prepare_patient(frame.to_csv(index=False).encode(), representation=TIME_AWARE)
    assert prepared.inputs.shape == (72, 120)
    np.testing.assert_array_equal(prepared.inputs[:5, 40], [1, 1, 0, 1, 1])
    np.testing.assert_allclose(prepared.inputs[:5, 80], np.log1p([1, 2, 0, 1, 2]))
    np.testing.assert_allclose(prepared.inputs[:, 81], np.log1p(np.arange(1, 73)))
    np.testing.assert_array_equal(prepared.inputs[:, 80+names.index("ICULOS")], 0)
    frame.iloc[5:, :5] = 999
    frame["SepsisLabel"] = 1
    changed = prepare_patient(frame.to_csv(index=False).encode(), representation=TIME_AWARE)
    np.testing.assert_array_equal(prepared.inputs[:5], changed.inputs[:5])
    assert prepared.labels is None


def test_cached_inputs_padding_and_class_counts(tmp_path):
    base = tmp_path/"data/processed"
    (base/"train").mkdir(parents=True)
    pd.DataFrame({"patient_id": ["a", "b", "c", "d"],
                  "split": ["train", "train", "val", "test"]}).to_csv(base/"split_manifest.csv", index=False)
    (base/"preprocessing_config.json").write_text(json.dumps({"feature_names": list(range(40))}))
    for pid, length in [("a", 73), ("b", 2)]:
        observed = np.zeros((length, 40), dtype=np.float32)
        stored = np.concatenate([observed, observed, np.log1p(elapsed_hours(observed))], axis=1)
        labels = np.zeros(length, dtype=np.float32)
        labels[[0, -1]] = 1
        np.savez(base/"train"/f"{pid}.npz", X=stored, y=labels)
    dataset = CachedPatients("train", tmp_path, representation=TIME_AWARE)
    legacy = CachedPatients("train", tmp_path)
    assert dataset.n_input == 120 and legacy.n_input == 80
    assert dataset.hours == legacy.hours == 74
    assert dataset.positives == legacy.positives == 3
    assert dataset.pos_weight == legacy.pos_weight
    x, y, mask = collate([dataset[0], dataset[1]])
    assert x.shape == (2, 72, 120) and mask.sum() == 74
    assert torch.count_nonzero(x[1, 2:]) == 0
    assert y[mask].sum() == 3
    np.testing.assert_array_equal(x[0, :, :80], legacy[0][0])


def test_time_aware_checkpoint_roundtrip_and_causal_outputs(tmp_path):
    torch.set_num_threads(2)
    cfg = {"num_channels": [4, 4], "kernel_size": 3, "dropout": 0.0}
    model = TCN(120, **cfg).eval()
    checkpoint = tmp_path/"untrained_fixture.pt"
    torch.save(model.state_dict(), checkpoint)
    spec = {**input_metadata(TIME_AWARE), "checkpoint": checkpoint, "model_cfg": cfg,
            "checkpoint_sha256": sha256(checkpoint),
            "preprocessing_sha256": preprocessing_sha256(ROOT/"data/processed/preprocessing_config.json")}
    loaded = load_model(spec)
    content = synthetic_patient_bytes(ROOT)
    patient = prepare_patient(content, representation=TIME_AWARE)
    with torch.inference_mode():
        expected = torch.sigmoid(model(torch.from_numpy(patient.inputs)[None]))[0].numpy()
    result = score_patient(loaded, patient, .5)
    np.testing.assert_array_equal(result["Model score"], expected)
    patient.inputs[10:] += 10
    changed = score_patient(loaded, patient, .5)
    np.testing.assert_allclose(changed["Model score"][:10], expected[:10], atol=1e-7)
    with pytest.raises(ValueError, match="width"):
        load_model({**spec, "n_input": 80})
    with pytest.raises(ValueError, match="require"):
        load_model({**spec, "checkpoint_sha256": None})
    with pytest.raises(ValueError, match="Unknown"):
        load_model({**spec, "representation": "unknown"})
