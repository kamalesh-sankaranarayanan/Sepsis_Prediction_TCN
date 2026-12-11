# Limitations

- Hourly positives are severely imbalanced, so accuracy is not informative and precision remains low.
- The historical test set was examined during development; it is not untouched independent confirmation.
- No external dataset or external hospital validation has been performed.
- Three seeds provide descriptive variability only; no statistical significance claim is made.
- Causal attention did not improve average precision in the matched E2 ablation.
- Early-warning tasks predict supplied dataset labels within future rows; this is not equivalent to predicting clinical onset.
- The 72-row cap and right-censoring alter eligible populations for different context and horizon analyses.
- Permutation and donor-replacement explanations describe model sensitivity, not causal physiology or treatment effects.
- The Streamlit dashboard is a local research prototype, not a clinically validated diagnostic system.
