# Methodology and Results Summary

## Reproducible protocol

- Fixed patient-level split: 28,235 / 6,050 / 6,051 patients.
- Training-only preprocessing means and scales.
- 40 clinical + 40 observation indicators + 40 elapsed-time channels.
- Causal dilated TCN; right-padding excluded from losses and metrics.
- BCE with Adam, learning rate 0.001, weight decay 0.0001, batch size 64.
- Threshold selected from validation F1 only.
- Validation AP is the primary selection metric.
- Historical test values are descriptive because the test split was examined during development.

## Key verified values

| Item | Value |
|---|---:|
| Patients | 40,336 |
| E1 channels | 120 |
| Best Stage 7 validation AP | 0.07371 |
| Stage 7 mean validation AP | 0.07057 ± 0.00322 |
| Existing six-epoch reference AP | 0.06954 |
| Automated tests previously recorded | 78 |

Detailed tables and figures remain in `experiments_stage8/stage8_20261210T000000Z`.
