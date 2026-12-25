import json
from pathlib import Path

import numpy as np
import torch

from src.journal_models import FEATURES, ReferenceTCN, clinical_values, clinical_inputs


def test_clinical_relationships_and_invalid_source():
    config = json.loads((Path(__file__).resolve().parents[1]/'data/processed/preprocessing_config.json').read_text())
    x = np.zeros((3, 120), dtype=np.float32)
    raw = {'HR': 100, 'SBP': 120, 'MAP': 80, 'DBP': 70, 'BUN': 20, 'Creatinine': 1, 'O2Sat': 98, 'FiO2': .5}
    for name, value in raw.items():
        i = config['feature_names'].index(name)
        x[:, i] = (value-config['training_means'][i])/config['training_stds'][i]
    x[1, 40+config['feature_names'].index('MAP')] = 1
    x[2, config['feature_names'].index('Creatinine')] = -config['training_means'][config['feature_names'].index('Creatinine')]/config['training_stds'][config['feature_names'].index('Creatinine')]
    values, valid = clinical_values(x, config)
    assert np.allclose(values[0], [100/120, 1.25, 50, 20, 196], rtol=1e-5)
    assert not valid[1, 1] and not valid[2, 3]
    stats = dict(feature_names=list(FEATURES), means=[0]*5, stds=[1]*5)
    result = clinical_inputs(x, config, stats)
    assert result.shape == (3, 130)
    assert np.array_equal(result[:, :120], x)
    assert result[1, 121] == 0 and result[1, 126] == 0
    assert np.allclose(clinical_inputs(x[:1], config, stats), result[:1])


def test_reference_prefix_causality():
    torch.manual_seed(0)
    model = ReferenceTCN().eval()
    x = torch.randn(2, 12, 120)
    altered = x.clone()
    altered[:, 6:] = torch.randn_like(altered[:, 6:])*10
    with torch.no_grad():
        assert torch.allclose(model(x)[:, :6], model(altered)[:, :6])
        assert torch.allclose(model(x)[:, :6], model(x[:, :6]), atol=1e-6)
