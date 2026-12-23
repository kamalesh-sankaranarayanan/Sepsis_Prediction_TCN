"""Causality and padding checks for Stage 3; all new models are untrained fixtures."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.attention import CausalTemporalAttention
from src.inference import load_model, prepare_patient, preprocessing_sha256, score_patient
from src.models import AttentionTCN, TCN, ATTENTION_ARCHITECTURE, build_model
from src.representation import TIME_AWARE, input_metadata
from src.study import ROOT, collate, predict, sha256
from tests.synthetic_data import synthetic_patient_bytes

CFG = {"num_channels": [8, 8], "kernel_size": 3, "dropout": 0.0}


@pytest.fixture(autouse=True)
def deterministic_fixture():
    torch.set_num_threads(2)
    with torch.random.fork_rng():
        torch.manual_seed(42)
        yield


def test_known_attention_average_and_masks():
    attention = CausalTemporalAttention(2)
    with torch.no_grad():
        attention.query.weight.zero_()
        attention.key.weight.zero_()
        attention.value.weight.copy_(torch.eye(2))
        attention.output.weight.copy_(torch.eye(2))
    hidden = torch.tensor([[[2., 4.], [4., 8.], [6., 12.], [999., 999.]]])
    valid = torch.tensor([[True, True, True, False]])
    context, weights = attention(hidden, valid)
    torch.testing.assert_close(context, torch.tensor([[[2., 4.], [3., 6.], [4., 8.], [0., 0.]]]))
    torch.testing.assert_close(weights[0], torch.tensor([[1., 0., 0., 0.], [.5, .5, 0., 0.],
                                                       [1/3, 1/3, 1/3, 0.], [0., 0., 0., 0.]]))


def test_attention_all_masked_rows_finite_backward():
    attention = CausalTemporalAttention(4)
    hidden = torch.randn(3, 5, 4, requires_grad=True)
    valid = torch.tensor([[False]*5, [True, False, True, False, False], [True]*5])
    context, weights = attention(hidden, valid)
    assert torch.isfinite(context).all() and torch.isfinite(weights).all()
    assert torch.count_nonzero(context[0]) == 0
    assert torch.count_nonzero(weights[0]) == 0
    torch.testing.assert_close(weights.sum(-1), valid.float())
    assert torch.count_nonzero(weights.triu(1)) == 0
    assert torch.count_nonzero(weights[1, :, 1]) == 0
    (context.square().sum() + weights.square().sum()).backward()
    assert torch.isfinite(hidden.grad).all()
    assert torch.count_nonzero(hidden.grad[~valid]) == 0
    for parameter in attention.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_attention_future_perturbation_and_gradient():
    attention = CausalTemporalAttention(4).eval()
    hidden = torch.randn(1, 8, 4, requires_grad=True)
    valid = torch.ones(1, 8, dtype=torch.bool)
    context, weights = attention(hidden, valid)
    changed = hidden.detach().clone()
    changed[:, 4:] += 100
    after, after_weights = attention(changed, valid)
    torch.testing.assert_close(context[:, :4], after[:, :4])
    torch.testing.assert_close(weights[:, :4], after_weights[:, :4])
    context[:, 3].sum().backward()
    assert torch.count_nonzero(hidden.grad[:, 4:]) == 0
    assert hidden.grad[:, :4].abs().sum() > 0


def test_model_variable_lengths_padding_and_prefix_equivalence():
    model = AttentionTCN(120, **CFG).eval()
    inputs = torch.randn(3, 9, 120)
    lengths = torch.tensor([9, 4, 0])
    valid = torch.arange(9)[None] < lengths[:, None]
    logits, weights = model(inputs, lengths, return_attention=True)
    assert logits.shape == (3, 9) and weights.shape == (3, 9, 9)
    assert torch.count_nonzero(logits[~valid]) == 0
    torch.testing.assert_close(weights.sum(-1), valid.float())
    torch.testing.assert_close(logits, model(inputs, valid_mask=valid))
    changed = inputs.clone()
    changed[~valid] = torch.nan
    changed_logits, changed_weights = model(changed, lengths, return_attention=True)
    torch.testing.assert_close(logits, changed_logits)
    torch.testing.assert_close(weights, changed_weights)
    for i, length in enumerate([9, 4]):
        single, single_weights = model(inputs[i:i+1, :length], return_attention=True)
        torch.testing.assert_close(logits[i, :length], single[0], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(weights[i, :length, :length], single_weights[0], atol=1e-6, rtol=1e-5)
    extended = torch.cat([inputs, torch.randn(3, 5, 120)], dim=1)
    longer_logits, longer_weights = model(extended, lengths, return_attention=True)
    torch.testing.assert_close(logits, longer_logits[:, :9], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(weights, longer_weights[:, :9, :9], atol=1e-6, rtol=1e-5)


def test_model_future_causality_and_finite_parameter_gradients():
    model = AttentionTCN(120, **CFG)
    inputs = torch.randn(2, 10, 120, requires_grad=True)
    lengths = torch.tensor([10, 6])
    before = model(inputs, lengths)
    changed = inputs.detach().clone()
    changed[:, 5:] = torch.randn_like(changed[:, 5:])*50
    torch.testing.assert_close(before[:, :5], model(changed, lengths)[:, :5])
    before[:, 4].sum().backward()
    assert torch.count_nonzero(inputs.grad[:, 5:]) == 0
    assert inputs.grad[:, :5].abs().sum() > 0
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_model_all_padding_and_one_row():
    model = AttentionTCN(120, **CFG)
    empty = torch.randn(2, 3, 120, requires_grad=True)
    logits, weights = model(empty, torch.zeros(2, dtype=torch.long), return_attention=True)
    assert torch.count_nonzero(logits) == torch.count_nonzero(weights) == 0
    logits.sum().backward()
    assert torch.isfinite(empty.grad).all() and torch.count_nonzero(empty.grad) == 0
    one, one_weights = model(torch.randn(1, 1, 120), return_attention=True)
    assert one.shape == (1, 1)
    torch.testing.assert_close(one_weights, torch.ones(1, 1, 1))


@pytest.mark.parametrize("kwargs", [
    {"lengths": torch.tensor([6])},
    {"lengths": torch.tensor([-1])},
    {"lengths": torch.tensor([2.5])},
    {"valid_mask": torch.ones(1, 5)},
    {"valid_mask": torch.tensor([[True, False, True, False, False]])},
    {"lengths": torch.tensor([5]), "valid_mask": torch.ones(1, 5, dtype=torch.bool)},
])
def test_reject_invalid_padding_contract(kwargs):
    with pytest.raises(ValueError):
        AttentionTCN(120, **CFG)(torch.randn(1, 5, 120), **kwargs)


def test_predict_passes_lengths_and_excludes_padding():
    class CheckedModel(AttentionTCN):
        def forward(self, x, lengths=None, **kwargs):
            assert lengths is not None
            return super().forward(x, lengths, **kwargs)
    model = CheckedModel(120, **CFG).eval()
    patients = [(torch.randn(4, 120), torch.tensor([0., 1., 0., 0.])),
                (torch.randn(2, 120), torch.tensor([0., 1.]))]
    truth, probabilities = predict(model, DataLoader(patients, batch_size=2, collate_fn=collate))
    np.testing.assert_array_equal(truth, [0, 1, 0, 0, 0, 1])
    assert probabilities.shape == (6,)


def test_architecture_checkpoint_roundtrip_and_incompatible_rejection(tmp_path):
    model = build_model("tcn_attention", 120, CFG).eval()
    checkpoint = tmp_path/"untrained_attention_fixture.pt"
    torch.save(model.state_dict(), checkpoint)
    spec = {**input_metadata(TIME_AWARE), "architecture": ATTENTION_ARCHITECTURE,
            "checkpoint": checkpoint, "checkpoint_sha256": sha256(checkpoint),
            "preprocessing_sha256": preprocessing_sha256(ROOT/"data/processed/preprocessing_config.json"),
            "model_cfg": CFG}
    loaded = load_model(spec)
    patient = prepare_patient(synthetic_patient_bytes(ROOT),
                              representation=TIME_AWARE)
    np.testing.assert_array_equal(score_patient(model, patient, .5)["Model score"],
                                  score_patient(loaded, patient, .5)["Model score"])
    with pytest.raises(ValueError, match="architecture"):
        load_model({**spec, "architecture": "typo"})
    without_architecture = {key: value for key, value in spec.items() if key != "architecture"}
    with pytest.raises(RuntimeError):
        load_model(without_architecture)
    with pytest.raises(RuntimeError):
        model.load_state_dict(TCN(120, **CFG).state_dict())
