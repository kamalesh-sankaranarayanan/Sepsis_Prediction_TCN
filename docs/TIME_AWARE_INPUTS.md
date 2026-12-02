# Stage 2: time-aware input representation

Completed 2026-11-27. This stage implements and tests input plumbing, not a trained time-aware model or a measured performance improvement. Attention, ablation training and UI selection of time-aware models remain later stages.

## Contract

Existing patient files remain unchanged: `X` is `(T,120)` with scaled clinical values, **observed** indicators, and `log1p(delta)`, each with 40 columns. Stored observation indicators use 1 for an original measurement. Labels remain the supplied hourly SepsisLabel values.

The new model contract is `clinical_missingness_log_delta_v1`:

| Columns | Meaning |
|---|---|
| 0:40 | Imputed, scaled clinical features |
| 40:80 | Original missingness: 1 = missing, 0 = observed |
| 80:120 | `log1p(delta)` for each feature |

Within each block, feature order is the saved `preprocessing_config.json` feature_names order. Batches are `(B,T,120)`. The existing `clinical_missingness_v1` contract remains `(B,T,80)` and is the default. No existing checkpoint is reinterpreted as having 120 inputs.

For each feature, initialize elapsed time to zero before the first row. At an observed row, reset delta to zero; at a missing row, increment the previous delta by one. Thus `[missing, missing, observed, missing, missing]` yields `[1,2,0,1,2]`. A never-observed feature yields `1,2,3,...`. State resets per patient. Leading gaps measure elapsed rows in the available record, not a known last observation before admission. ICULOS starting above 1 does not change this convention.

The units are consecutive hourly rows. Upload parsing already rejects nonconsecutive ICULOS; the raw preprocessing script still assumes consecutive rows. Delta receives only `log1p`, with no clipping, fitted statistics or further normalization. The shared adapter checks finite values, binary masks and the complete retained-prefix delta recurrence when consuming the time-aware representation. It rejects inconsistent stored deltas rather than repairing data silently.

Clinical scaling and causal forward filling retain the saved training-only means/scales. No statistics were refitted and no backward filling was added. Padding remains zero with a separate validity mask; padded zeros are not interpreted as actual observations by the loss/metric path. The first-72-row protocol and class-weight counting are unchanged.

## Integration and files

| File | Change |
|---|---|
| `src/representation.py` (new) | Shared elapsed recurrence, stored-to-model adapter and versioned metadata |
| `src/preprocess.py` | Uses the shared elapsed helper; equivalent recurrence, no preprocessing run |
| `src/sequence_builder.py` | Adds SepsisDatasetTimeAware; leaves the legacy observed-mask SepsisDatasetDelta contract intact |
| `src/study.py` | CachedPatients accepts an explicit representation, exposes input metadata and width; defaults to 80 |
| `src/inference.py` | Explicit representation option for uploads and checkpoint loading; time-aware loads require checkpoint/preprocessing hashes |
| `tests/test_time_aware.py` (new) | Eight cases including parametrized raw correspondence checks |
| `docs/TIME_AWARE_INPUTS.md` (new), `docs/PROJECT_AUDIT.md` | Stage outcome and status |

Opt in programmatically:

```python
from src.representation import TIME_AWARE, input_metadata
from src.study import CachedPatients
from src.inference import prepare_patient

dataset = CachedPatients("train", representation=TIME_AWARE)
patient = prepare_patient(content, representation=TIME_AWARE)
metadata = input_metadata(TIME_AWARE)
```

Future experiment specifications must persist this metadata, the model configuration, the preprocessing SHA256 and checkpoint SHA256. The checkpoint loader defaults absent representation metadata to the historical 80-channel contract, checks declared width, and requires both hashes for the new contract. Future UI integration must pass the chosen model's representation into prepare_patient. The current model discovery/UI intentionally continues to select only existing trained 80-channel models. No 120-channel checkpoint is advertised as trained.

## Verification

Commands run:

```text
python -B -m pytest -q -p no:cacheprovider
python -B -m src.check_demo --verify-originals
```

- Full suite: **37 passed in 23.30 seconds**, including the 29 existing tests and 8 Stage 2 cases.
- Readiness: real 48-row patient inference succeeded; all **56 original artifact hashes matched**.
- Raw-to-processed equality: two patients from each of train, validation and test (six total), comparing all 120 retained input channels, masks and labels. Prefix uploads match the corresponding full-upload prefix exactly. This is a sample check, not a new exhaustive 40,336-patient raw correspondence audit.
- Synthetic checks cover leading and never-observed features, patient reset, observed resets, 72-row truncation, label-independent inputs, future-row changes, invalid masks/deltas, and padded class counts.
- Shared delta recurrence matches the inherited last-seen implementation on a 400-row synthetic sequence.
- A temporary **untrained** 120-input TCN fixture verifies checkpoint round-trip, output dimensions, causal outputs and metadata rejection. This produces no research performance result and does not alter saved models.
- Existing Streamlit tests, real historical checkpoint tests and V2 protocol tests pass.

The initial sandboxed targeted run passed six cases but could not create two pytest temporary fixtures (WinError 5). The full suite then passed with approved access to pytest's temporary directory. No package installation was performed.

## Remaining scope

Time-aware accuracy is unknown until controlled ablations. No model was trained, no results or patient artifacts were overwritten, and nothing was committed or pushed in this stage. The existing experiment runners still use their 80-input defaults; Stage 4 will introduce the explicit E0/E1/E2 protocol. Stage 3 is the next approval-gated step: a separately tested causal temporal attention module.
