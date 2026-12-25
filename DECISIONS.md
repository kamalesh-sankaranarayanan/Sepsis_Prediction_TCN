# Decisions
- Independent clone preserves original checkout; authoritative remote is ten commits newer. Preserve both versions with refs and bundle.
- Use D: data read only. The original raw dataset and processed cache remain the data source.
- Historical test was previously examined. Validation comparisons are descriptive, historical test exploratory, and bootstrap cannot resolve exposure.
- Use first 72 rows and fixed validation-F1 thresholds. Select models solely on validation.

- Official utility evaluated on scored prefixes only. All 1,274 cross-check cases matched the retrieved official source; thresholds remain historical fixed values. Report both observable-transition and all-positive-prefix warning coverage, and count episode starts, not positive hours.
- Clinical relationship values rely on simultaneous observed pairs with validity masks and train-only normalization. Reference paper Table 6 specifies three widths/dilations and global max pooling; use kernel 3 (unspecified in paper), causal prefix max, and matched original hourly task. No paper score is compared directly.
- Validation seed 43 has one near-threshold positive-hour difference under current CPU environment; fixed threshold retained. No re-optimization against stored result.

- The existing Streamlit package was too old for the repository requirement. Use a workspace-only 1.51 overlay for regression; no app changes or system package upgrades. First run's six failures were reproduced as API mismatch, second full run passed 81/7 skipped.
- Clinical screening did not exceed historical AP. A fresh E1 seed43 run is justified because old training used a different PyTorch environment, enabling a stricter controlled comparison. No additional seeds or hyperparameter search.
