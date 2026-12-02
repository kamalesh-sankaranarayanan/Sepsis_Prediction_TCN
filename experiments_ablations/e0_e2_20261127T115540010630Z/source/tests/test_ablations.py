import json

import pytest
import torch

from src.run_ablations import MATRIX, InputView, fit, lock_selection


class TinyPatients:
    def __init__(self):
        generator = torch.Generator().manual_seed(7)
        self.items = [(torch.randn(4, 120, generator=generator), torch.tensor([0., 0., 0., 1.])),
                      (torch.randn(2, 120, generator=generator), torch.tensor([0., 1.]))]
        self.hours = 6
        self.pos_weight = 2.

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def test_input_views_preserve_patients_labels_and_order():
    data = TinyPatients()
    for spec in MATRIX:
        view = InputView(data, spec["representation"])
        assert len(view) == len(data)
        for i in range(len(data)):
            x, y = view[i]
            torch.testing.assert_close(x[:, :80], data[i][0][:, :80])
            assert y is data[i][1]
            assert x.shape[1] == (80 if spec["name"] == "E0" else 120)


def test_selection_uses_validation_and_lock_cannot_be_overwritten(tmp_path):
    rows = [{"name": "E0", "validation": {"auprc": .1, "f1": .3}, "test": {"auprc": .9}},
            {"name": "E1", "validation": {"auprc": .2, "f1": .2}, "test": {"auprc": .1}},
            {"name": "E2", "validation": {"auprc": .2, "f1": .2}, "test": {"auprc": .8}}]
    lock = lock_selection(tmp_path, rows, "fixture-hash")
    assert lock["selected"] == "E1" and lock["selection_used_test"] is False
    with pytest.raises(FileExistsError):
        lock_selection(tmp_path, rows, "fixture-hash")


@pytest.mark.parametrize("spec", MATRIX)
def test_tiny_fit_writes_loadable_artifacts_and_masks_padding(tmp_path, spec):
    torch.set_num_threads(2)
    data = TinyPatients()
    out = tmp_path/spec["name"]
    result = fit(spec, data, data, out, epochs=1, batch_size=2,
                 model_cfg={"num_channels": [4], "kernel_size": 3, "dropout": 0.0})
    assert result["validation"]["hours"] == 6
    assert result["validation"]["positive_hours"] == 2
    assert result["epochs_trained"] == result["best_epoch"] == 1
    assert torch.load(out/"best.pt", weights_only=True)
    assert json.loads((out/"history.json").read_text())[0]["train_loss"] > 0
