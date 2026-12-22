# Viva questions and technically accurate answers

### Why use a TCN?

It models ordered sequences with causal convolutions, parallel training, and dilations that expand temporal receptive field without using future rows.

### Why preserve missingness?

Clinical measurement availability can contain information about care processes and acuity. The project tests this hypothesis by retaining observation indicators rather than treating imputation as the complete representation.

### What are the 120 inputs?

Forty scaled clinical features, forty original observation indicators, and forty log elapsed-time features.

### Is this clinical-onset prediction?

No. The main task predicts the supplied hourly `SepsisLabel`. The separate 6-hour and 12-hour studies forecast supplied labels within future rows and do not guarantee clinical lead time.

### Which metric is used for selection?

Validation average precision is the primary selection metric because hourly positives are rare. Thresholds are selected from validation F1, not test data.

### Did attention improve the model?

Not in the matched E0/E1/E2 AP comparison. E2 increased recall but did not demonstrate an AP improvement.

### Why is the test set not called untouched?

It was examined during development, so it is reported only descriptively and cannot support an untouched external-generalisation claim.

### What is the best reported result?

Stage 7 seed 43 achieved validation AP 0.07371; the three-seed mean was 0.07057 ± 0.00322. These are validation results and are seed-sensitive.

### Can the dashboard diagnose sepsis?

No. It is a local research demonstration and is not calibrated, clinically validated, or approved for care decisions.
