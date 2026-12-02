import json
from pathlib import Path

import pytest
import torch

from src.run_ablations import MATRIX, InputView, fit, lock_selection
from src.study import sha256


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
    out = tmp_path/(spec["name"]+"_restarted")
    result = fit(spec, data, data, out, epochs=1, batch_size=2,
                 model_cfg={"num_channels": [4], "kernel_size": 3, "dropout": 0.0})
    assert result["validation"]["hours"] == 6
    assert result["validation"]["positive_hours"] == 2
    assert result["epochs_trained"] == result["best_epoch"] == 1
    assert result["checkpoint"] == f"{out.name}/best.pt"
    assert torch.load(out/"best.pt", weights_only=True)
    assert json.loads((out/"history.json").read_text())[0]["train_loss"] > 0


def test_recovery_verifies_dependencies_and_refuses_post_lock(tmp_path, monkeypatch):
    from src import recover_ablations as recovery
    monkeypatch.setattr(recovery, "ROOT", tmp_path)
    monkeypatch.setattr(recovery, "protected_hashes", lambda: {"fixture": "unchanged"})
    out = tmp_path/"run"
    (out/"E0").mkdir(parents=True)
    (tmp_path/"src").mkdir()
    sources = {}
    for name in ("models.py", "attention.py", "study.py", "representation.py"):
        path = tmp_path/"src"/name
        path.write_text("# fixture")
        sources[str(Path("src")/name)] = sha256(path)
    (out/"config.json").write_text(json.dumps({"matrix": MATRIX, "source_sha256": sources}))
    (out/"original_artifact_hashes.json").write_text(json.dumps({"fixture": "unchanged"}))
    checkpoint = out/"E0/best.pt"
    checkpoint.write_bytes(b"fixture")
    (out/"E0/summary.json").write_text(json.dumps({"checkpoint": "E0/best.pt", "checkpoint_sha256": sha256(checkpoint)}))
    assert list(recovery.verify_recovery(out)[2]) == ["E0"]
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        recovery.verify_recovery(out)
    (out/"selection_locked.json").write_text("{}")
    with pytest.raises(ValueError, match="before test"):
        recovery.verify_recovery(out)


def test_epoch_recovery_matches_uninterrupted_training(tmp_path, monkeypatch):
    import builtins
    data = TinyPatients()
    spec = MATRIX[0]
    cfg = {"num_channels": [4], "kernel_size": 3, "dropout": .2}
    fit(spec, data, data, tmp_path/"control", epochs=2, model_cfg=cfg, batch_size=2)
    original_print = builtins.print
    def stop_after_epoch(*args, **kwargs):
        if args and str(args[0]).startswith("E0 epoch 1:"):
            raise KeyboardInterrupt("simulated interruption after durable epoch state")
        original_print(*args, **kwargs)
    with monkeypatch.context() as context:
        context.setattr(builtins, "print", stop_after_epoch)
        with pytest.raises(KeyboardInterrupt):
            fit(spec, data, data, tmp_path/"resume", epochs=2, model_cfg=cfg, batch_size=2)
    result = fit(spec, data, data, tmp_path/"resume", epochs=2, model_cfg=cfg, batch_size=2)
    expected = torch.load(tmp_path/"control/best.pt", weights_only=True)
    actual = torch.load(tmp_path/"resume/best.pt", weights_only=True)
    assert all(torch.equal(expected[key], actual[key]) for key in expected)
    assert result["epochs_trained"] == 2
