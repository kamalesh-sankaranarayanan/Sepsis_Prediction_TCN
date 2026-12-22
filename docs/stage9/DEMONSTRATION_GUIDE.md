# Demonstration guide

## Safe five-minute sequence

1. Launch with `python -m streamlit run app.py`.
2. Explain the research disclaimer and optional password gate.
3. Use a non-identifying synthetic patient file with the 40 required columns and sequential `ICULOS` values.
4. Show validation feedback, retained rows, observed-feature fraction, and missing-cell count.
5. Click **Generate hourly scores**.
6. Explain the latest score, peak score, fixed validation threshold, threshold crossings, and the hourly timeline.
7. Open measurement availability and explain that masks represent original observations before imputation.
8. Open explainability panels and state that they describe model sensitivity/attention, not causality.
9. Show the Research evaluation tab and explicitly distinguish validation-selected research metrics from the uploaded patient.
10. Close with limitations: historical test examination, no external validation, severe imbalance, and no clinical deployment claim.

Do not use real patient identifiers in a presentation demo. The app accepts local files and does not persist uploads.

## Synthetic file requirements

Use the existing 40 feature names from `data/processed/preprocessing_config.json`; provide 4–8 rows, sequential positive integer `ICULOS` values, and optional binary `SepsisLabel`. Leave several clinical cells blank to demonstrate observation masks. Do not present synthetic scores as model validation results.
