import pytest

from src.completion_catalog import extension_models
from src.inference import prepare_patient, preprocessing_sha256, score_patient
from src.study import ROOT
from tests.synthetic_data import synthetic_patient_bytes


def test_empty_upload_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        prepare_patient(b"")


def test_schema_mismatch_rejected():
    with pytest.raises(ValueError, match="Schema mismatch"):
        prepare_patient(b"ICULOS|SepsisLabel\n1|0\n")


def test_nonsequential_hours_rejected():
    source = synthetic_patient_bytes(ROOT)
    lines = source.decode("utf-8").splitlines()
    columns = lines[0].split("|")
    hour_index = columns.index("ICULOS")
    first = lines[1].split("|")
    first[hour_index] = "3"
    lines[1] = "|".join(first)
    text = "\n".join(lines)
    with pytest.raises(ValueError, match="ICULOS"):
        prepare_patient(text.encode())


def test_invalid_threshold_rejected():
    patient = prepare_patient(synthetic_patient_bytes(ROOT))

    class ZeroModel:
        def __call__(self, value):
            import torch
            return torch.zeros((1, value.shape[1]))

    with pytest.raises(ValueError, match="threshold"):
        score_patient(ZeroModel(), patient, 1.5)


def test_preprocessing_hash_is_stable_across_line_endings(tmp_path):
    source = ROOT / "data/processed/preprocessing_config.json"
    linux_copy = tmp_path / "preprocessing_config.json"
    linux_copy.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
    expected = next(s for s in extension_models() if s["architecture"] == "causal_tcn_v1")["preprocessing_sha256"]
    assert preprocessing_sha256(linux_copy) == expected
