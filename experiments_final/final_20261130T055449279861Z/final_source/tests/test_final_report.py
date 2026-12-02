import numpy as np
import pandas as pd
import pytest

from src.finalize_study import verify_prediction, warning_metrics
from src.study import metrics


def test_prediction_report_verifies_metrics_and_membership(tmp_path):
    path = tmp_path/"predictions.npz"
    y, score = np.array([0, 1, 0]), np.array([.1, .8, .4])
    np.savez(path, y=y, score=score, patient_ids=np.array(["a", "b"]), lengths=np.array([2, 1]))
    expected = metrics(y, score, .5)
    assert len(verify_prediction(path, expected, {"a", "b"})[0]) == 2
    with pytest.raises(ValueError, match="IDs"):
        verify_prediction(path, expected, {"a"})
    with pytest.raises(ValueError, match="Metric mismatch"):
        verify_prediction(path, {**expected, "f1": .5}, {"a", "b"})


def test_exact_landmark_warning_is_not_window_recall(tmp_path, monkeypatch):
    import src.finalize_study as report
    monkeypatch.setattr(report, "ROOT", tmp_path)
    base = tmp_path/"data/processed/test"
    base.mkdir(parents=True)
    np.savez(base/"a.npz", y=np.r_[np.zeros(8), np.ones(2)])
    np.savez(base/"b.npz", y=np.r_[np.zeros(3), np.ones(2)])
    # Event a: first alert at row4, 4h before label. Exact 6h landmark misses.
    score = np.zeros(11); score[4] = .9
    np.savez(tmp_path/"horizon_6h_test_predictions.npz", patient_ids=np.array(["a", "b"]),
             lengths=np.array([8, 3]), score=score)
    manifest = pd.DataFrame({"patient_id": ["a", "b"], "split": ["test", "test"], "sepsis_positive": [1, 1]})
    result = warning_metrics(tmp_path, {"horizon_hours": 6, "test": {"threshold": .5}}, manifest)
    assert result["event_patients_with_exact_landmark"] == 1
    assert result["sensitivity_at_exact_h_before_first_label"] == 0
    assert result["event_sensitivity_within_available_warning_window"] == 1
    assert result["median_first_alert_lead_hours_before_label"] == 4
