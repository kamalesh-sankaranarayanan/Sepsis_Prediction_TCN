# Stage 8 final checklist

- [x] Selected checkpoint, configuration, preprocessing hash and seed recorded.
- [x] Patient-level split statistics and architecture tables generated.
- [x] E0/E1/E2 ablation and linear baseline tables generated.
- [x] Sequence-length and training-budget tables generated.
- [x] Three-seed mean and sample SD generated.
- [x] Early-warning metrics and eligibility counts included.
- [x] Learning curves, model comparison and seed figures generated.
- [x] Existing explainability figures copied with provenance.
- [x] Methodology, limitations and exact reproduction instructions written.
- [x] 213 protected artifacts hash-verified.
- [x] Production UI and model discovery unchanged.
- [x] Full automated test suite: 78 passed.

Remaining: locked historical-test evaluation of the 20-epoch candidate or, preferably, validation on a genuinely untouched external dataset. Do not describe the selected research checkpoint as clinically validated.

Commands:

```text
python -B -m src.stage7_optimization
python -B -m src.stage7_seeds
python -B -m pytest -q -p no:cacheprovider
python -B -m streamlit run app.py
```
