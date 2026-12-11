# Methodology and results freeze

The study uses 40,336 PhysioNet patient records with fixed patient-level train/validation/test splits (28,235/6,050/6,051). Training-only means and scales are saved in the preprocessing configuration. Missing clinical values are forward-filled within each patient and then filled with training means; original missingness indicators remain available to the model. Elapsed time resets to zero on observed measurements, increments across missing hourly rows, starts at 1 for leading missing rows, and is represented as log1p elapsed rows.

The E1 model is a four-block causal TCN with 64 channels per block, kernel size 3, dilations 1/2/4/8, LayerNorm, ReLU and dropout 0.2. It produces one hourly logit from 120 channels: 40 clinical values, 40 missingness indicators and 40 elapsed-time features. Right-padding is masked in losses and metrics. Causal convolutions and attention never use future rows.

The Stage 8 research candidate uses BCE, Adam (learning rate 0.001, weight decay 0.0001), batch size 64, maximum 20 epochs and validation-AP early stopping with patience 3. Thresholds are chosen from validation F1 only. Average precision is the saved sklearn average precision; it is not trapezoidal PR area. The selected seed-43 checkpoint is a descriptive best individual validation checkpoint among predeclared seeds, not a production replacement.

All tables and figures in this directory are generated from saved experiments. No completed training was rerun during the freeze. The historical test split was previously examined during development and is not an untouched independent test set.
