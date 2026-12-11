# Stage 7 final high-value optimization

Stage 7 used a new isolated run: `experiments_stage7/stage7_20261208T123834990222Z`. The production model, UI, split manifest, labels, historical reports and 213 protected artifacts were not changed. All selection used the common validation cohort of 6,050 patients and 223,640 first-72-hour target rows. The historical test set was not used.

## A. Sequence-length retraining

Each candidate used the E1 time-aware TCN, BCE, Adam learning rate 0.001, weight decay 0.0001, batch size 64, dropout 0.2, six-epoch maximum and patience two. Training prefixes varied; all candidates were evaluated on the same first-72 validation timestamps.

| Training history | Training valid hours | Training prevalence | Validation AP | ROC-AUC | Precision | Recall | F1 | Best epoch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 rows | 991,625 | 1.197% | 0.05637 | 0.78053 | 8.70% | 18.75% | 11.88% | 6 |
| 72 rows | 1,039,892 | 1.373% | 0.06801 | 0.79557 | 9.14% | 25.02% | 13.39% | 5 |
| 96 rows | 1,054,387 | 1.508% | 0.06545 | 0.79104 | 9.08% | 22.25% | 12.90% | 5 |
| Full history | 1,085,958 | 1.798% | 0.06800 | 0.79558 | 9.59% | 19.74% | 12.91% | 6 |

Full-history training uses complete records up to 336 rows. The common validation target remains first 72 rows. None of the sequence-length candidates exceeds the existing locked six-epoch BCE AP 0.06954. Longer-context results from an earlier inference-only audit must not be compared as retraining gains because they changed the scored cohort prevalence.

## B. Longer training

The same E1/BCE configuration was trained with a 20-epoch maximum and patience three. The best seed-42 checkpoint occurred at epoch 12:

| Candidate | AP | ROC-AUC | Precision | Recall | F1 | Best epoch |
|---|---:|---:|---:|---:|---:|---:|
| Existing six-epoch BCE | 0.06954 | 0.80339 | 9.47% | 23.64% | 13.53% | 6 |
| 20-epoch BCE, seed 42 | **0.07072** | 0.79901 | **12.72%** | 15.05% | **13.79%** | 12 |

Validation AP improved slightly, while recall fell at the validation-F1 threshold. This is a ranking/operating-point trade-off, not a universal improvement in every metric.

## C. Three-seed confirmation of longer training

| Seed | AP | ROC-AUC | Precision | Recall | F1 | Best epoch |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.07072 | 0.79901 | 12.72% | 15.05% | 13.79% | 12 |
| 43 | **0.07371** | **0.80543** | 9.46% | **25.06%** | **13.73%** | 8 |
| 44 | 0.06727 | 0.79899 | 8.74% | 22.78% | 12.64% | 7 |
| Mean | 0.07057 | 0.80114 | 10.31% | 20.96% | 13.39% | — |
| Sample SD | 0.00322 | 0.00371 | 2.12 percentage points | 5.24 percentage points | 0.65 percentage points | — |

The mean validation AP is above the existing six-epoch seed-42 value, but the seed range includes 0.06727, below that reference. The gain is therefore promising but modest and seed-sensitive; it is not proof of robust generalization.

## D. Final research decision

- Sequence length: no retrained 48/72/96/full candidate improved validation AP over the existing locked six-epoch BCE checkpoint. Longer history remains a hypothesis, not a demonstrated gain under this matched run.
- Longer training: the 20-epoch early-stopped configuration is the strongest new candidate by validation AP and has a plausible convergence explanation. It costs substantially more CPU time and does not improve every threshold metric.
- Confirmation: three seeds show a positive mean AP relative to the old six-epoch reference, but variability is material and seed 44 is lower. No significance claim is made.
- Promotion: do not replace the production/UI checkpoint or report historical test improvement yet. The historical test set was previously examined. The 20-epoch candidate should be evaluated once on that test set only after a separately recorded lock, or preferably on a genuinely untouched external cohort.

## Recommended configuration

For further research, use the **E1 time-aware TCN with BCE, 72-row input, and a 20-epoch maximum with validation-AP early stopping (patience three)**. It is preferable because it is the only new configuration with a validation-AP gain under the common cohort and it preserves the elapsed-time contribution already supported by E0/E1. Keep the existing production checkpoint active until locked historical-test evaluation or external validation is completed.

## Reproduction

```text
python -B -m src.stage7_optimization
python -B -m src.stage7_seeds
```

All Stage 7 checkpoints, histories, recovery states, cohort counts, protocol and seed results are in `experiments_stage7/stage7_20261208T123834990222Z`. No package installation, test selection, label change or production UI modification was performed.
