# Project context
- Baseline 13fefe4a67dfbefea0096bd7bb216c55b053f9cb. Local D:\Final Year Project\Sepsis_Prediction_TCN at 43a2e7d2f2eec4375d1bb1672ee60093a11293e0 is clean and preserved.
- Backup ../pre-journal-backup.bundle, verified complete; refs backup/pre-journal-enhancements, backup/pre-local-harish, v1.0-pre-journal.
- Data original D: checkout data/processed read only. Manifest and preprocessing hashes match. ML Python C:\Users\haris\AppData\Local\Programs\Python\Python310\python.exe.
- src/study.py: split_paths, CachedPatients, collate, exact validation F1 threshold, sklearn AP. src/representation.py validates observed mask and elapsed recurrence. src/performance_study.py: inference, training, checkpoint loading; src/run_ablations.py model factory. src/inference.py dashboard inference.
- E0 80 channels clinical+missingness, E1 120 with log elapsed hours, E2 E1 plus causal attention. Four residual blocks of 64 channels, kernel 3, dropout .2. First 72 rows, original hourly labels.
- Frozen Stage 8 research seed 43, Stage 7 BCE 20 max epochs patience 3; validation AP .0737117 threshold .04441937. Six-epoch BCE seed 42 AP .06954196 threshold .04094610. Validation 223640 hours, 6050 patients, 3029 positive hours. Prediction NPZ ignored by Git.
