import io

import pytest
from streamlit.testing.v1 import AppTest

from src.completion_catalog import extension_models
from src.study import ROOT
from tests.synthetic_data import synthetic_patient_bytes


@pytest.mark.parametrize("architecture", ["causal_tcn_v1", "causal_attention_tcn_v1"])
def test_completed_time_aware_models_run_in_existing_ui(monkeypatch, architecture):
    import streamlit
    import src.inference as inference
    spec = next(s for s in extension_models() if s["architecture"] == architecture)
    monkeypatch.setattr(inference, "available_models", lambda: [spec])
    raw = synthetic_patient_bytes(ROOT)
    monkeypatch.setattr(streamlit, "file_uploader", lambda *a, **kw: io.BytesIO(raw))
    app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any(m.label == "Latest model score" for m in app.metric)
    assert any(s.value == "Feature availability and elapsed time" for s in app.subheader)
    if spec.get("training_reference") is not None and spec["training_reference"].is_file():
        assert any(s.value == "What changes the latest score?" for s in app.subheader)
    elif spec.get("training_reference") is not None:
        assert any("sensitivity explanation is unavailable" in c.value for c in app.caption)
    if spec.get("global_importance") is not None:
        assert any(s.value == "Global feature sensitivity" for s in app.subheader)
    if architecture == "causal_attention_tcn_v1":
        assert any(s.value == "Temporal attention: latest prediction" for s in app.subheader)


def test_incomplete_final_study_not_advertised(tmp_path):
    folder = tmp_path/"experiments_final/pending"
    folder.mkdir(parents=True)
    (folder/"status.json").write_text('{"status":"running"}')
    assert extension_models(tmp_path) == []
