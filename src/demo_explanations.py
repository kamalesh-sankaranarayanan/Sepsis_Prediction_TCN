"""Small explanation panels for the existing Streamlit patient explorer."""
import json

import numpy as np
import pandas as pd
import streamlit as st

from .inference import read_statistics
from .models import ATTENTION_ARCHITECTURE
from .practical_explanations import local_effects, attention_weights


def render_explanations(model, patient, spec):
    names, _, _ = read_statistics()
    st.subheader("Feature availability and elapsed time")
    table = {"Feature": names, "Originally missing at latest hour": patient.inputs[-1, 40:80].astype(bool)}
    if patient.inputs.shape[1] == 120:
        table["Hours since observation (record convention)"] = np.expm1(patient.inputs[-1, 80:120]).round(2)
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption("Leading missing values count from the start of this record; a previous pre-admission measurement time is unknown.")
    reference_path = spec.get("training_reference")
    if reference_path is not None and reference_path.is_file():
        with np.load(reference_path, allow_pickle=False) as z:
            reference = z["inputs"]
        local = local_effects(model, patient.inputs, reference)
        effects = pd.DataFrame({"Feature": names, "Score difference": local["effects"]})
        effects = effects.iloc[np.argsort(np.abs(effects["Score difference"].to_numpy()))[-12:]]
        st.subheader("What changes the latest score?")
        st.bar_chart(effects.set_index("Feature"), horizontal=True, color="#087e8b")
        st.caption("Each feature's entire value, missingness and elapsed-time history is replaced with a fixed training patient's history. Positive differences mean the replacement lowered this score. This is a sensitivity check, not SHAP or a causal explanation; donor choice and correlated features matter.")
    elif reference_path is not None:
        st.caption("Patient-specific sensitivity explanation is unavailable because the saved training reference artifact is not present.")
    if spec.get("architecture") == ATTENTION_ARCHITECTURE:
        weights = attention_weights(model, patient.inputs)
        st.subheader("Temporal attention: latest prediction")
        st.bar_chart(pd.DataFrame({"ICULOS": patient.hours, "Attention weight": weights[-1]}).set_index("ICULOS"), color="#6366f1")
        with st.expander("Full causal attention matrix"):
            st.dataframe(pd.DataFrame(weights, index=patient.hours, columns=patient.hours), width="stretch")
        st.caption("Weights allocate attention across earlier/current hidden states. They are not clinical feature importance and do not establish causal explanations. Future hours receive zero weight.")
    else:
        st.caption("This selected model has no attention layer. Choose E2 to inspect its temporal attention; those weights belong to E2, not this model.")
    global_path = spec.get("global_importance")
    if global_path is not None and global_path.is_file():
        result = json.loads(global_path.read_text())
        st.subheader("Global feature sensitivity")
        frame = pd.DataFrame({"Feature": result["feature_names"], "AP decrease": result["drop_mean"]}).sort_values("AP decrease").tail(15)
        st.bar_chart(frame.set_index("Feature"), horizontal=True, color="#087e8b")
        st.caption(f"Grouped trajectory permutation on {result['patients']} held-out patients, {result['repeats']} repeats. This describes the saved model and evaluation sample, not the uploaded patient.")
