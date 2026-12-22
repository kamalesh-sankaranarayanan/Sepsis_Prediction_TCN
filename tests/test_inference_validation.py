import pytest

from src.inference import prepare_patient, score_patient
from src.study import ROOT


def test_empty_upload_rejected():
    with pytest.raises(ValueError, match="nonempty"):
        prepare_patient(b"")


def test_schema_mismatch_rejected():
    with pytest.raises(ValueError, match="Schema mismatch"):
        prepare_patient(b"ICULOS|SepsisLabel\n1|0\n")


def test_nonsequential_hours_rejected():
    source = (ROOT / "data/raw/training/training_setA/p000005.psv").read_bytes()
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
    patient = prepare_patient((ROOT / "data/raw/training/training_setA/p000005.psv").read_bytes())

    class ZeroModel:
        def __call__(self, value):
            import torch
            return torch.zeros((1, value.shape[1]))

    with pytest.raises(ValueError, match="threshold"):
        score_patient(ZeroModel(), patient, 1.5)
