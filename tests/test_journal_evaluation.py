import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

from src.journal_evaluation import RankedHours, patient_row, patient_metrics, utility_parts, bootstrap


def test_alert_episodes_and_censoring():
    rows = pd.DataFrame([
        patient_row(np.array([0, 0, 0, 1, 1]), np.array([0, 1, 1, 0, 1], bool)),
        patient_row(np.zeros(24), np.array([1, 1, 0, 1] + [0]*20, bool)),
        patient_row(np.array([1, 1]), np.array([0, 1], bool)),
        patient_row(np.array([0, 1]), np.zeros(2, bool)),
    ])
    result = patient_metrics(rows)
    assert rows.episodes.tolist() == [2, 2, 1, 0]
    assert result['patient_sensitivity'] == 2/3
    assert result['patient_specificity'] == 0
    assert result['valid_warning_proportion'] == .5
    assert result['valid_warning_proportion_all_septic'] == 1/3
    assert result['lead_median'] == 2
    assert result['alert_event_precision'] == 1/5
    assert result['false_alarms_per_patient_day'] == 48/33


def test_weighted_tied_scores_match_explicit_patient_resampling():
    y = np.array([0, 1, 0, 1, 0])
    score = np.array([.2, .6, .6, .2, .1])
    ids = np.array([0, 0, 1, 1, 2])
    weights = np.array([2, 0, 3])
    result = RankedHours(y, score, ids, .4).evaluate(weights)
    expanded = np.repeat(np.arange(len(y)), weights[ids])
    assert np.isclose(result['ap'], average_precision_score(y[expanded], score[expanded]))
    assert np.isclose(result['auroc'], roc_auc_score(y[expanded], score[expanded]))
    assert np.isclose(result['f1'], f1_score(y[expanded], score[expanded] >= .4))


def test_official_utility_example():
    actual = utility_parts(np.array([0, 0, 0, 0, 1, 1]), np.array([0, 0, 1, 1, 1, 1], bool))
    assert np.isclose(actual[0], 3.388888888888889)


def test_paired_bootstrap_rejects_mismatched_patient_order():
    rows = pd.DataFrame({'patient_id': ['p1', 'p2']})
    with pytest.raises(ValueError, match='identical patient IDs'):
        bootstrap({'a': (None, rows), 'b': (None, rows.iloc[::-1])}, 10, 42)
