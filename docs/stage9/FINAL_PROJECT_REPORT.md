# Time-Aware Attention-Enhanced TCN for Explainable Early Sepsis Prediction

## Abstract

This project develops a missingness-aware, time-aware Temporal Convolutional Network (TCN) for hourly sepsis-label prediction from ICU time series. The pipeline preserves the original observation pattern, imputes values using training-only statistics, and augments 40 clinical variables with 40 observation indicators and 40 elapsed-time features. Patient-level splits prevent patient overlap across development cohorts. The selected research configuration is an E1 causal TCN using 72 hourly rows, binary cross-entropy, Adam, and validation-average-precision early stopping. The best individual validation average precision was 0.07371 (seed 43); the three-seed mean was 0.07057 ± 0.00322. These are research metrics on the fixed validation cohort, not clinical-performance claims.

**Keywords:** sepsis prediction, ICU time series, missingness, elapsed time, temporal convolutional network, explainable machine learning.

## 1. Introduction and problem statement

Sepsis is a time-critical clinical syndrome. ICU records combine heterogeneous measurements, irregular observation patterns, severe class imbalance, and temporal dependence. The task is to classify the supplied hourly `SepsisLabel` from current and historical observations while avoiding future information. The project asks whether explicit missingness and elapsed-time representations improve a causal TCN over simpler sequence and linear baselines.

## 2. Literature context and research gap

Prior clinical time-series methods include recurrent models with missingness handling (for example GRU-D) and TCNs with causal dilated convolutions. The project does not claim superiority over published work. Its focused contribution is a controlled local comparison: preserve observation masks and elapsed time, hold patient splits and training procedures fixed, and quantify the contribution of each representation through E0/E1/E2 ablations.

## 3. Objectives and contributions

1. Build a reproducible patient-level sepsis-label prediction pipeline.
2. Preserve original missingness rather than hiding it through imputation.
3. Add elapsed-time features that reset on observations and age across missing rows.
4. Compare baseline, ablated, linear, and TCN configurations under matched validation procedures.
5. Provide a local dashboard with score timelines, measurement availability, and model-sensitivity explanations.

## 4. Dataset and preprocessing

The study uses 40,336 PhysioNet/CinC 2019 ICU patient records with fixed patient-level splits: 28,235 train, 6,050 validation, and 6,051 test patients. The target is the supplied binary `SepsisLabel`; the implementation does not replace it with a clinical-onset target. Statistics are fitted on training patients only. Within each patient, values are forward-filled and leading gaps are filled with training means. Original observation masks remain available to the model. Elapsed time is zero at an observed measurement, increments through missing rows, starts at one for leading missing rows, and is represented as `log1p` elapsed rows. Right-padding is masked during training and evaluation.

## 5. Proposed E1 architecture

E1 uses 120 channels: 40 scaled clinical values, 40 observation/missingness indicators, and 40 elapsed-time channels. Four causal residual TCN blocks use 64 channels, kernel size 3, dilations 1/2/4/8, LayerNorm, ReLU, and dropout 0.2. Causality ensures that each hourly output uses only current and earlier rows. The selected research training configuration uses BCE, Adam (learning rate 0.001, weight decay 0.0001), batch size 64, maximum 20 epochs, and validation-AP early stopping with patience 3.

## 6. Experimental results

### Baseline comparison

On the saved matched validation comparison, the linear SGD baseline achieved AP 0.02354 and ROC-AUC 0.69912. The TCN achieved AP 0.06954 and ROC-AUC 0.80340. The TCN therefore ranked better on this validation comparison; precision, recall, and F1 remain constrained by severe hourly imbalance.

### E0/E1/E2 ablation

| Configuration | AP | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| E0 | 0.06427 | 0.78893 | 0.10016 | 0.18587 | 0.13017 |
| E1 | 0.06920 | 0.80072 | 0.10155 | 0.20964 | 0.13682 |
| E2 | 0.06875 | 0.77959 | 0.08894 | 0.26378 | 0.13302 |

E1 improved AP relative to E0 in the matched ablation. E2 increased recall but did not improve AP or ROC-AUC in that comparison; temporal attention is therefore not demonstrated as an AP improvement.

### Early-warning experiments

The 6-hour and 12-hour experiments are separate future-label tasks on their eligible cohorts. They forecast supplied dataset labels within future rows; they are not proof of clinical-onset prediction or guaranteed warning time. Their saved tables and figures are in the Stage 8 output directory.

### Stage 7 optimisation and seeds

Retrained 48, 72, 96, and full-history candidates were evaluated on a common first-72 validation cohort. None exceeded the existing locked six-epoch AP 0.06954. Longer E1 training produced validation AP 0.07072 (seed 42), 0.07371 (seed 43), and 0.06727 (seed 44), with mean 0.07057 ± 0.00322. The gain is modest and seed-sensitive; no significance claim is made.

## 7. Explainability and dashboard

The Streamlit dashboard accepts a single CSV/PSV patient file, applies the saved preprocessing, displays hourly scores and the fixed validation threshold, shows observed-feature availability, and renders model-sensitivity/attention explanations where available. Explanations describe model sensitivity or attention allocation; they do not establish physiological causality. Uploads are processed locally and are not persisted by the application.

## 8. Limitations

- Hourly positives are severely imbalanced.
- The historical test set was examined during development and is not an untouched independent test set.
- No external hospital or external-dataset validation exists.
- Three seeds provide descriptive variability only.
- Dataset-label forecasting is not equivalent to clinical-onset prediction.
- The 72-row cap changes eligible populations for context and horizon studies.
- The dashboard is a research prototype, not a clinically validated diagnostic system.

## 9. Conclusion and future work

The project provides a reproducible missingness- and time-aware TCN study with patient-level separation, controlled ablations, multi-seed validation, saved artifacts, and a demonstration dashboard. The strongest research candidate is E1 with 72 rows and validation-AP early stopping at a 20-epoch maximum, while the existing production checkpoint remains unchanged. Future work should lock a single final model before evaluation on an untouched external cohort, assess calibration, and conduct prospective clinical validation.

## References

1. PhysioNet/CinC Challenge 2019, *Early Prediction of Sepsis from Clinical Data* (dataset and challenge task).
2. Bai, S., Kolter, J. Z., and Koltun, V. *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling* (TCN foundations).
3. Che, Z. et al. *Recurrent Neural Networks for Multivariate Time Series with Missing Values* (GRU-D missingness-aware recurrent modelling).

The project does not claim that these references are directly comparable to the local protocol or that the local model is superior to them.
