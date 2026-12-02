import numpy as np
import pytest
import torch

from src.completion_data import horizon_target
from src.practical_explanations import local_effects, permutation_importance
from src.run_ablations import training_loss


def test_horizon_transition_and_censoring():
    y = np.r_[np.zeros(15), np.ones(5)]
    target, reason = horizon_target(y, 6)
    np.testing.assert_array_equal(target, np.r_[np.zeros(9), np.ones(6)])
    assert reason == "observed_transition" and len(target) == 15
    twelve, _ = horizon_target(y, 12)
    np.testing.assert_array_equal(twelve, np.r_[np.zeros(3), np.ones(12)])
    assert len(horizon_target(np.zeros(20), 6)[0]) == 14
    assert len(horizon_target(np.ones(10), 6)[0]) == 0
    assert horizon_target(np.array([0, 1, 0]), 6)[1] == "nonmonotone_labels"
    assert horizon_target(np.zeros(5), 6)[1] == "insufficient_followup"
    # Follow-up labels after the 72-row input cap remain available as targets.
    target, _ = horizon_target(np.r_[np.zeros(75), np.ones(5)], 6)
    assert len(target) == 72 and target.sum() == 3


@pytest.mark.parametrize("kind", ["bce", "weighted_bce", "focal"])
def test_losses_are_finite_and_use_valid_supplied_rows(kind):
    logits = torch.tensor([-100., 0., 100.], requires_grad=True)
    labels = torch.tensor([0., 1., 1.])
    loss = training_loss(logits, labels, kind, 4.)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):
        training_loss(logits, labels, "unknown", 4.)


class FeatureModel(torch.nn.Module):
    def forward(self, x, lengths=None):
        return x[:, :, 0] + .1*x[:, :, 40] + .01*x[:, :, 80]


def test_local_perturbation_uses_only_prefix_and_groups_channels():
    x = np.ones((8, 120), dtype=np.float32)
    reference = np.zeros((72, 120), dtype=np.float32)
    first = local_effects(FeatureModel(), x, reference, 3)
    x[4:] = 10000
    second = local_effects(FeatureModel(), x, reference, 3)
    np.testing.assert_array_equal(first["effects"], second["effects"])
    assert first["effects"][0] > 0 and np.count_nonzero(first["effects"]) == 1
    np.testing.assert_allclose(first["effects"][0], torch.sigmoid(torch.tensor(1.11)).item()-.5)


def test_global_permutation_excludes_padding_and_has_both_classes():
    torch.set_num_threads(2)
    items = []
    for length in [4, 4, 2, 2]:
        y = torch.arange(length).remainder(2).float()
        x = torch.zeros(length, 120)
        x[:, 0] = y
        items.append((x, y))
    result = permutation_importance(FeatureModel(), items, repeats=2)
    assert result["hours"] == 12 and result["positive_hours"] == 6
    assert len(result["drop_mean"]) == 40
    assert result["movable_patients"] == 4
