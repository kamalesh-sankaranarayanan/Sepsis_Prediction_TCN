"""Local research UI. Launch: python -m streamlit run app.py"""
from pathlib import Path
import hmac
import logging
import os

import pandas as pd
import streamlit as st
import torch

from src.inference import available_models, load_model, prepare_patient, score_patient
from src.representation import MISSINGNESS, TIME_AWARE
from src.models import TCN_ARCHITECTURE
from src.demo_explanations import render_explanations

logging.basicConfig(level=os.getenv("SEPSIS_LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
LOGGER = logging.getLogger("sepsis_dashboard")


def require_access() -> None:
    """Password-protect deployments when SEPSIS_APP_PASSWORD is configured."""
    expected = os.getenv("SEPSIS_APP_PASSWORD")
    if not expected or st.session_state.get("authenticated"):
        return
    st.markdown("### Restricted research dashboard")
    st.caption("Enter the configured application password to continue.")
    supplied = st.text_input("Application password", type="password")
    if st.button("Sign in", type="primary"):
        if hmac.compare_digest(supplied, expected):
            st.session_state.authenticated = True
            LOGGER.info("dashboard_login_success")
            st.rerun()
        LOGGER.warning("dashboard_login_failed")
        st.error("Incorrect password.")
    st.stop()

st.set_page_config(page_title="Sepsis | Research Explorer", page_icon="◌", layout="wide")
require_access()
torch.set_num_threads(4)
st.markdown("<style>" + (Path(__file__).parent / "assets/dashboard.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)
st.markdown('<div class="eyebrow">CLINICAL TIME SERIES · RESEARCH PROTOTYPE</div>', unsafe_allow_html=True)
st.title("Sepsis research explorer")
st.caption("Time-aware TCN research · First 72 available hourly rows · Local inference")
st.markdown('''<div class="hero"><span class="badge">FINAL YEAR PROJECT · RESEARCH DASHBOARD</span>
<div class="hero-title">Explore the signal. Understand the uncertainty.</div>
<p>Follow a patient’s hourly model scores and see how missing measurements are represented in a causal temporal convolutional network.</p>
<div class="hero-facts"><span><b>40,336</b>Patients in the study</span><span><b>72 rows</b>Maximum patient window</span>
<span><b>Up to 120</b>Clinical, missingness and elapsed-time inputs</span></div></div>''', unsafe_allow_html=True)
st.info("Research prototype, not a clinically validated diagnostic tool. Scores are not calibrated clinical probabilities, diagnoses, or validated six-hour forecasts.")


@st.cache_resource
def cached_model(checkpoint, modified, model_cfg_json, checkpoint_hash, preprocessing_hash,
                 representation=MISSINGNESS, architecture=TCN_ARCHITECTURE):
    import json
    return load_model({"checkpoint": Path(checkpoint), "model_cfg": json.loads(model_cfg_json),
                       "checkpoint_sha256": checkpoint_hash, "preprocessing_sha256": preprocessing_hash,
                       "representation": representation, "architecture": architecture})


try:
    # Resolve through the module so integration tests and deployments can replace
    # the model catalog without bypassing the real inference path.
    import src.inference as inference_module
    choices = inference_module.available_models()
except Exception:
    st.error("Model metadata could not be read. Check that the saved metrics and experiment metadata are present.")
    st.stop()
with st.sidebar:
    st.markdown('<div class="brand">Sepsis<span> · Explorer</span></div>', unsafe_allow_html=True)
    st.caption("Temporal modelling research")
    st.markdown('<div class="section-label">MODEL CONFIGURATION</div>', unsafe_allow_html=True)
    chosen = st.selectbox("Model", choices, format_func=lambda s: s["name"])
    st.caption(chosen["kind"])
    st.metric("Saved study threshold", f"{chosen['threshold']:.6f}")
    input_description = "40 clinical + 40 missingness" + (" + 40 elapsed-time inputs" if chosen.get("representation") == TIME_AWARE else " inputs")
    st.caption(input_description + ". Threshold fixed from validation, not adjusted on this patient.")
    st.divider()
    st.markdown("**Data handling**\n\nUploads stay in this local process. Patient data and scores are not saved by the app. Clear the upload to remove it from the view.")
    st.divider()
    st.markdown("**Reading the output**\n\nA threshold crossing is a model flag. A low score does not establish the absence of sepsis.")

upload_tab, study_tab, method_tab = st.tabs(["Patient explorer", "Research evaluation", "Study overview"])
with upload_tab:
    st.markdown('<div class="section-label">PATIENT INPUT</div>', unsafe_allow_html=True)
    st.subheader("Explore one patient")
    st.write("Upload a CSV or pipe-delimited PSV containing the 40 PhysioNet features. SepsisLabel is optional and is used only as a reference overlay.")
    upload = st.file_uploader("Patient time series", type=["csv", "psv"], help="UTF-8, at most 2 MiB. ICULOS must advance by exactly one hour.")
    if upload is None:
        st.markdown('''<div class="welcome"><h3>Your patient timeline starts here</h3>
        <p>Upload one patient’s hourly measurements to explore model scores and data availability.</p>
        <div class="steps"><div class="step"><strong>01 · Upload a file</strong>Choose a CSV or PSV with the 40 required clinical features.</div>
        <div class="step"><strong>02 · Review the data</strong>Check the retained hours and how many measurements are available.</div>
        <div class="step"><strong>03 · Explore scores</strong>Generate a timeline using the saved model and study threshold.</div></div></div>''', unsafe_allow_html=True)
        st.caption("Ready for a patient file. No predictions are shown until a real checkpoint runs.")
    else:
        try:
            patient = prepare_patient(upload.getvalue(), representation=chosen.get("representation", MISSINGNESS))
        except (ValueError, KeyError, OSError) as exc:
            st.error(str(exc))
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows to score", len(patient.inputs))
            c2.metric("Trailing rows excluded", patient.total_rows-len(patient.inputs))
            c3.metric("Observed features", f"{patient.observed_fraction.mean():.1%}")
            if patient.total_rows > 72:
                st.warning(f"Only the first 72 of {patient.total_rows} hourly rows will be scored, matching the retained study.")
            if patient.invalid_values:
                st.warning(f"{patient.invalid_values} nonnumeric or infinite feature values were treated as missing, matching training preprocessing. Check the source data.")
            st.caption(f"{patient.missing_values} missing feature cells in the retained rows will use within-patient forward fill, then saved training means for leading gaps.")
            if st.button("Generate hourly scores", type="primary", width="stretch"):
                try:
                    import json
                    path = chosen["checkpoint"]
                    with st.spinner("Running the saved TCN on this patient..."):
                        model = cached_model(str(path), path.stat().st_mtime_ns, json.dumps(chosen["model_cfg"], sort_keys=True),
                                             chosen.get("checkpoint_sha256"), chosen.get("preprocessing_sha256"),
                                             chosen.get("representation", MISSINGNESS), chosen.get("architecture", TCN_ARCHITECTURE))
                        output = score_patient(model, patient, chosen["threshold"])
                except FileNotFoundError:
                    LOGGER.exception("inference_checkpoint_missing")
                    st.error("The selected checkpoint is missing. Restore its matching artifact before running inference.")
                except Exception:
                    LOGGER.exception("inference_failed")
                    st.error("Inference failed. Verify the checkpoint and saved preprocessing configuration. No substitute predictions were generated.")
                else:
                    st.markdown('<div class="section-label">PREDICTION RESULTS</div>', unsafe_allow_html=True)
                    st.subheader("Patient score summary")
                    a, b, c = st.columns(3)
                    a.metric("Latest model score", f"{output['Model score'].iloc[-1]:.4f}")
                    b.metric("Peak model score", f"{output['Model score'].max():.4f}")
                    c.metric("Hours above study threshold", int(output['Above study threshold'].sum()))
                    flag = "Positive model flag" if output['Above study threshold'].iloc[-1] else "Negative model flag"
                    status_class = "flagged" if output["Above study threshold"].iloc[-1] else ""
                    st.markdown(f'<div class="result-status {status_class}"><strong>{flag}</strong><p>Latest score compared with the saved study threshold. This is a research prediction, not a diagnosis; a low score does not rule out sepsis.</p></div>', unsafe_allow_html=True)
                    chart_columns = ["Model score", "Study threshold"]
                    if "Supplied label" in output:
                        chart_columns.append("Supplied label")
                    st.subheader("Hourly model scores")
                    st.line_chart(output.set_index("ICULOS")[chart_columns], x_label="Recorded ICU hour", y_label="Score / supplied binary label", height=380,
                                  color=["#087e8b", "#b45309", "#7c3aed"][:len(chart_columns)])
                    st.caption("These are individual hourly predictions. Aggregate research metrics are shown in the separate Research evaluation tab.")
                    with st.expander("Measurement availability over time"):
                        st.caption("Fraction of the 40 features originally observed at each hour, before filling missing values.")
                        st.bar_chart(output.set_index("ICULOS")[["Observed feature fraction"]],
                                     color="#087e8b", height=230, x_label="Recorded ICU hour", y_label="Observed fraction")
                    st.subheader("Hourly results")
                    st.dataframe(output, hide_index=True, width="stretch", column_config={
                        "Model score": st.column_config.NumberColumn(format="%.4f"),
                        "Study threshold": st.column_config.NumberColumn(format="%.4f"),
                        "Observed feature fraction": st.column_config.ProgressColumn("Measurement availability", min_value=0, max_value=1, format="%.2f"),
                    })
                    try:
                        render_explanations(model, patient, chosen)
                    except Exception as exc:
                        st.warning(f"Explanations could not be generated: {exc}. The model scores above remain available; no substitute explanations were generated.")

with study_tab:
    st.subheader("Aggregate held-out evaluation")
    st.caption("Retrospective first-72-row study: 6,051 patients, 222,297 test hours, 3,060 positive hours (1.377%). These metrics do not describe the uploaded patient.")
    m = chosen["test"]
    cols = st.columns(3)
    for col, key in zip(cols, ["auprc", "auroc", "f1"]):
        col.metric({"auprc": "PR-AUC", "auroc": "ROC-AUC", "f1": "F1-score"}[key], f"{m[key]:.4f}")
    cols = st.columns(3)
    for col, key in zip(cols, ["precision", "recall", "accuracy"]):
        col.metric(key.capitalize(), f"{m[key]:.2%}")
    st.caption("Positive hours are rare: accuracy alone can be misleading. Read precision and recall alongside PR-AUC.")
    import json
    from src.study import ROOT
    history = json.loads((ROOT/"results/proposed_tcn_metrics.json").read_text())
    comparison = []
    for label, values in [("Historical baseline (unweighted)", history["TCN_Baseline"]),
                           ("Historical proposed", history["TCN_Proposed"]), (chosen["name"], m)]:
        if comparison and label == "Historical proposed TCN":
            continue
        comparison.append({"Model": label, **{k: values[k] for k in ["accuracy", "precision", "recall", "f1", "auroc", "auprc"]}})
    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame(comparison), hide_index=True, width="stretch", column_config={
        key: st.column_config.NumberColumn(label, format="%.4f")
        for key, label in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                           ("f1", "F1-score"), ("auroc", "ROC-AUC"), ("auprc", "PR-AUC")]
    })
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Prediction outcomes")
        st.caption("Retained test hours · Fixed validation-selected threshold")
        st.markdown(f'''<div class="matrix">
        <div class="matrix-cell"><b>{m['tn']:,}</b>True negatives<small>Negative label · Below threshold</small></div>
        <div class="matrix-cell error"><b>{m['fp']:,}</b>False positives<small>Negative label · Threshold crossed</small></div>
        <div class="matrix-cell error"><b>{m['fn']:,}</b>False negatives<small>Positive label · Below threshold</small></div>
        <div class="matrix-cell"><b>{m['tp']:,}</b>True positives<small>Positive label · Threshold crossed</small></div>
        </div>''', unsafe_allow_html=True)
    with right:
        st.subheader("Understanding the metrics")
        with st.container(border=True):
            st.markdown("**Precision** — Of the flagged hours, how many have a positive label?\n\n"
                        "**Recall** — Of all positive-labelled hours, how many were flagged?\n\n"
                        "**PR-AUC** — Summarises the precision–recall trade-off across thresholds.\n\n"
                        "**F1-score** — Balances precision and recall at the selected threshold.")
    st.markdown("""**Method.** Training-only saved statistics, patient-level splits, causal dilated convolutions, and original missingness indicators. New candidates are selected using validation AUPRC; their thresholds maximize validation F1.

**Limits.** The displayed metrics belong to this specific checkpoint. The historical test split has been used during development and is not fresh external validation. The first-72-row cap excludes later input history. No clinical calibration, causal explanation or diagnostic validation is established. The separately trained future-label tasks are not the hourly classifier shown here.""")
    directory = chosen.get("study_directory")
    if directory is not None:
        seeds_path = directory/"seed_summary.json"
        horizons_path = directory/"horizon_results.json"
        if seeds_path.is_file():
            seeds = json.loads(seeds_path.read_text())
            st.subheader("Three-seed variability")
            st.dataframe(pd.DataFrame(seeds["test"]).T.rename(columns={"std_ddof1": "Sample SD"}), width="stretch")
            st.caption(seeds["limitation"] + ". No statistical significance is claimed.")
        if horizons_path.is_file():
            horizons = json.loads(horizons_path.read_text())
            st.subheader("Separate future-label experiments")
            st.dataframe(pd.DataFrame([{"Horizon (hours)": r["horizon_hours"], "Eligible test patients": r["cohort"]["test"]["eligible_patients"],
                                        **{k: r["test"][k] for k in ("auroc", "auprc", "precision", "recall", "f1")}} for r in horizons]), hide_index=True)
            st.caption("Predicts first positive label within the next 6/12 hours on eligible pre-transition rows. These are separate trained models and cohorts, not the uploaded patient's hourly scores. Labels already precede clinical onset by six hours; the task does not guarantee a 6/12-hour warning.")

with method_tab:
    st.subheader("From clinical measurements to hourly scores")
    st.caption("The implemented research workflow, explained for the project demonstration.")
    st.markdown('''<div class="steps">
    <div class="step"><strong>01 · Prepare</strong>Preserve original missingness, forward-fill earlier measurements, then fill leading gaps with saved training means.</div>
    <div class="step"><strong>02 · Represent</strong>Combine 40 clinical values and 40 missingness indicators; time-aware models add 40 log elapsed-time features.</div>
    <div class="step"><strong>03 · Predict</strong>Run causal dilated convolutions and compare each hourly score with the saved validation-selected threshold.</div>
    </div>''', unsafe_allow_html=True)
    st.subheader("Study design")
    a, b, c = st.columns(3)
    a.metric("Training patients", "28,235")
    b.metric("Validation patients", "6,050")
    c.metric("Test patients", "6,051")
    with st.container(border=True):
        st.markdown("**Patient-level separation.** Patients do not overlap between splits. Preprocessing statistics come only from training data.\n\n"
                    "**Temporal model.** Four 64-channel TCN blocks use dilations of 1, 2, 4 and 8. Causal convolutions use current and earlier inputs.\n\n"
                    "**Study window.** Up to the first 72 available rows are scored. The first recorded row may occur after ICU hour 1.\n\n"
                    "**Prediction target.** This patient view uses original hourly sepsis labels. Separately trained future-label tasks are reported in Research evaluation and are not substituted for these hourly scores.")
    st.info("E1 uses 120 inputs including elapsed time. E2 additionally has causal temporal attention. Historical models use 80 inputs. Feature perturbation measures score sensitivity; attention allocates weight across time. Neither establishes clinical causation.")

st.markdown('<div class="footer">Sepsis Research Explorer · Missingness-aware TCN · Local research demonstration</div>', unsafe_allow_html=True)
