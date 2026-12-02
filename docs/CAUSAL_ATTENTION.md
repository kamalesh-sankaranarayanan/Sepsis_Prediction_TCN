# Stage 3: causal temporal attention

Completed 2026-11-27. This stage implements architecture and correctness tests only. No model training, threshold selection or performance comparison was performed. All new model outputs in tests come from untrained temporary fixtures.

## Architecture

The new `AttentionTCN` preserves the existing causal residual convolution stack and uses its `(B,T,H)` hidden states as input to a separate `CausalTemporalAttention` module. The default stack remains four 64-channel blocks with kernel 3 and dilations 1/2/4/8; each block has two convolutions. The original `TCN` forward path and parameter names are unchanged.

Attention is a single-head scaled dot product:

```text
Q = H Wq; K = H Wk; V = H Wv
A[t,s] = masked_softmax(Q[t] K[s] / sqrt(hidden_size))
context = (A V) Wo
logit[t] = Linear(LayerNorm(H[t] + context[t]))
```

The four attention projections have no bias. There is no attention-weight dropout, so returned weights on valid queries sum to one in both train and evaluation modes. Existing convolution-block dropout remains configured as before. LayerNorm acts on channels at each time, never across time. The residual path is intentional: attention weights alone do not summarize the entire route to an output.

An output hour `t` can attend only to valid hidden states at hours `s <= t`. Each hidden state itself uses only its current and earlier inputs. Attention therefore extends access to the available prefix while preserving online causality. This is a local project extension, not a reproduced attention component from the reference paper.

## Padding and return contract

- Inputs: `(B,T,C)`, with C=120 for the planned E2 experiment.
- Supply either integer `lengths` of shape `(B,)` or boolean `valid_mask` of shape `(B,T)`; True means a real row. Model masks must represent right padding. With neither argument, all rows are treated as real, appropriate for an unpadded single-patient upload.
- The standalone attention module also handles arbitrary boolean masks. It excludes both invalid keys and invalid queries.
- Padding is replaced with zero before the convolution stack. Even NaN padding sentinels cannot enter valid computations.
- Fully masked queries avoid an undefined all-negative-infinity softmax. Their context and weight rows are zero with finite backward gradients.
- Default result: `(B,T)` logits. `return_attention=True` returns `(logits, weights)`, where weights are `(B,query_time,key_time)`.
- Padded logits are zero placeholders. Their sigmoid would be 0.5; they must still be excluded from losses and metrics. `study.predict` now passes lengths derived from its validity mask and retains masked metric collection.
- Empty patients with allocated padding slots are handled for numerical tests; a tensor with zero time steps is rejected. Production dataset loading still rejects empty patient records.

Example (untrained architecture construction, not a trained predictor):

```python
from src.models import AttentionTCN

model = AttentionTCN(120, [64, 64, 64, 64], kernel_size=3, dropout=0.2)
logits, weights = model(batch, lengths=lengths, return_attention=True)
```

## Checkpoints and compatibility

New attention experiment specs must set `architecture="causal_attention_tcn_v1"`, alongside the Stage 2 `representation="clinical_missingness_log_delta_v1"`, input width, model configuration, checkpoint hash and preprocessing hash. The inference loader uses this explicit architecture identifier. Unknown identifiers fail. Historical specs without an architecture identifier retain `causal_tcn_v1` behavior. Strict state-dict loading rejects missing attention parameters or an attention checkpoint mislabelled as a plain TCN.

The model factory also accepts `tcn_attention`. Existing UI discovery continues to offer only existing trained models. No attention model is advertised or selected in the UI yet. Stage 4 must explicitly pass lengths/masks in its training forward call; existing experiment scripts have not been converted into an attention training protocol in this stage.

## Changed files

| File | Change |
|---|---|
| `src/attention.py` (new) | Independently testable causal temporal attention |
| `src/models.py` | AttentionTCN, architecture constants and factory route |
| `src/inference.py` | Explicit architecture loading with strict compatibility checks |
| `src/study.py` | Prediction forwards valid lengths |
| `tests/test_attention.py` (new) | Fourteen parametrized test cases |
| `docs/CAUSAL_ATTENTION.md` (new), `docs/PROJECT_AUDIT.md` | Design, evidence and stage status |

## Verification and limits

```text
python -B -m pytest -q -p no:cacheprovider
python -B -m src.check_demo --verify-originals
```

Full suite: **51 passed in 20.22 seconds**. Readiness check: existing selected model scored a real 48-row patient; all **56 original artifact hashes matched**. Tests used the approved access to pytest's temporary directory. No packages were installed.

New checks include a controlled uniform-attention arithmetic example, forbidden-weight zeros, valid-row normalization, all-masked finite gradients, future perturbation and zero future-input gradients, padding sentinel invariance, standalone-prefix equivalence, appended-padding invariance, one-row handling, invalid-mask rejection, metric padding exclusion and explicit architecture checkpoint round-trip. Existing 37 tests also pass, including Streamlit inference and Stage 2 raw/processed consistency.

These CPU float32 correctness tests do not establish predictive improvement, explanation faithfulness, mixed-precision behavior, GPU performance or full-stay feasibility. Attention uses quadratic time-by-time storage even when weights are not requested for return; full-stay memory assessment remains Stage 7. Weights describe allocation across temporal hidden states, not clinical feature contributions or causal medical explanations.

No original patient files, manifests, statistics, checkpoints or experiment results were replaced. No new research metrics were generated, and this stage was not committed or pushed. Stage 4 (controlled E0/E1/E2 ablations) requires user approval under the supplied execution strategy.
