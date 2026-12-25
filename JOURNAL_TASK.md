# Sepsis Prediction TCN — Journal Research Enhancement

## 1. Role and objective

Act as a senior machine learning engineer, biomedical AI researcher, research methodology specialist and software engineer.

Your objective is to enhance my existing sepsis prediction project to improve its suitability for peer-reviewed journal publication while preserving the existing working implementation.

Prioritize:

- Scientifically meaningful improvements.
- Modest but measurable predictive performance improvements.
- Fair experimental comparisons.
- Statistical reliability.
- Clinical relevance of evaluation.
- Reproducibility.
- Minimal implementation risk.
- Publication-ready results.

Do not unnecessarily redesign the existing architecture or introduce complexity that does not contribute to the research paper.

## 2. Critical deadline

Today is 25 December 2026.

My final-year project review is on 29 December 2026. I must complete and submit a properly formatted journal manuscript before the review.

**Hard development and experiment deadline: 26 December 2026, 12:00 PM IST.**

I intend to complete the manuscript by 27 December and reserve 28 December for corrections and review preparation.

Therefore:

- Target approximately 5–8 hours of implementation work, subject to the actual repository complexity.
- Avoid extensive hyperparameter searches.
- Reuse existing trained checkpoints and evaluation utilities wherever scientifically valid.
- Estimate training duration before launching expensive experiments.
- Run smoke tests before full training.
- Defer experiments that cannot reasonably finish within the deadline.
- Produce manuscript-ready results incrementally rather than waiting until every experiment finishes.
- Prioritize a stable and defensible research study over ambitious but incomplete improvements.

Do not assume that every proposed enhancement must succeed.

## 3. Repository and reference resources

GitHub repository:

https://github.com/kamalesh-sankaranarayanan/Sepsis_Prediction_TCN.git

Authoritative development branch:

https://github.com/kamalesh-sankaranarayanan/Sepsis_Prediction_TCN/tree/harish

The latest implementation is on the `harish` branch, not necessarily the default branch.

Reference paper:

"Explainable deep learning for early sepsis detection from ICU time-series data using XAI techniques"

Scientific Reports, 2026.

https://www.nature.com/articles/s41598-026-61652-x

DOI: 10.1038/s41598-026-61652-x

I will also provide the reference paper PDF.

Dataset:

https://physionet.org/content/challenge-2019/1.0.0/

Official challenge description and evaluation:

https://physionetchallenges.org/2019/

Use the actual reference paper and official challenge documentation when implementing the corresponding experiments.

## 4. Mandatory Git and backup strategy

The existing implementation must remain intact and independently functional.

Before making any source-code changes:

1. Inspect the current Git status, branch, remotes and commit history.
2. Fetch the latest remote `harish` branch.
3. Compare the local implementation with `origin/harish`.
4. Identify any newer local commits, uncommitted changes and relevant untracked files.
5. Do not overwrite, reset or discard any existing work.
6. Establish the latest verified working version as the baseline.
7. Create a verified backup snapshot that includes relevant uncommitted source changes, if any, without modifying the original working directory.
8. Create a backup branch named `backup/pre-journal-enhancements`.
9. Create a version tag named `v1.0-pre-journal`.
10. Create a new development branch named `journal-enhancements` from the verified baseline snapshot.
11. Perform all enhancements in a separate Git worktree or isolated project directory.
12. Preserve the original `harish` branch and its working directory.
13. Preserve existing checkpoints, results, configurations, dataset manifests and preprocessing artifacts.
14. Back up essential ignored or untracked artifacts separately because Git branches alone do not preserve them.
15. Create an independent Git bundle or equivalent recoverable repository backup if feasible.
16. Verify that the backup is recoverable before starting implementation.
17. Reuse the existing dataset in read-only mode where possible to avoid unnecessary duplication.
18. Check available disk space before creating large backups.

Do not:

- Modify `main` or `harish`.
- Force-push.
- Rewrite existing history.
- Delete branches.
- Use destructive reset or cleanup commands.
- Overwrite existing checkpoints or experimental results.
- Commit datasets, credentials, secrets or unnecessary large binary files.
- Push or merge changes to GitHub without my explicit approval.

If a proposed branch or tag already exists, inspect it and choose a safe alternative rather than overwriting it.

Maintain small, meaningful commits on the new development branch.

Report the original commit hash, backup location, development branch, worktree location and recovery instructions.

## 5. Current project context

The project is a reproducible deep-learning prototype for hourly sepsis-label prediction using ICU time-series data.

### Existing architecture

- Time-aware Temporal Convolutional Network.
- Causal dilated convolutions.
- Residual connections.
- Hourly classification.
- Optional causal temporal attention.
- Variable-length sequence support.

The time-aware input representation contains 120 channels:

- 40 clinical variables.
- 40 original missingness indicators.
- 40 elapsed-time features.

Elapsed-time features use a logarithmic transformation.

### Existing dataset and preprocessing

PhysioNet/CinC Challenge 2019:

- Total patients: 40,336.
- Training patients: 28,235.
- Validation patients: 6,050.
- Test patients: 6,051.

Existing preprocessing reportedly includes:

- Patient-level dataset separation.
- Training-only imputation statistics.
- Forward filling.
- Training-mean imputation for leading gaps.
- Original missingness preservation.
- Training-only normalization statistics.
- Original SepsisLabel preservation for the primary hourly prediction task.
- Padding-aware training and evaluation.

### Existing experiments

- Linear baseline.
- Baseline TCN.
- E0/E1/E2 ablation.
- BCE, weighted BCE and focal loss.
- Threshold optimization.
- Six-hour and twelve-hour future-label forecasting.
- 48-, 72-, 96-hour and full-history comparisons.
- Longer training experiments.
- Three-seed validation.
- Explainability and attention visualization.
- Dashboard and inference validation.
- Reproducibility and recovery checks.

### Reported latest results

These numbers are provided as project context and must be independently verified from actual experiment artifacts:

- Linear baseline validation AP: 0.02354.
- Baseline TCN validation AP: 0.06954.
- Best Stage 7 validation AP: 0.07371.
- Three-seed mean validation AP: 0.07057 ± 0.00322.

E1 reportedly outperformed E0.

E2 attention reportedly increased recall but did not improve AP. Therefore, attention must not be claimed as a predictive performance improvement without supporting evidence.

### Existing application

The Streamlit dashboard reportedly supports:

- Patient-file upload.
- Hourly prediction timeline.
- Fixed validation-selected threshold.
- Measurement availability.
- Missingness visualization.
- Elapsed-time visualization.
- Feature-sensitivity explanations.
- Attention visualization.
- Input validation.
- Safe error handling.
- Optional password protection.
- Checkpoint integrity verification.
- GitHub Actions CI.

The dashboard currently appears to use the first 72 available hourly rows. Verify this from the actual implementation.

### Known research limitations

- The historical test set has been examined during development.
- No external hospital dataset has been used.
- Only three seeds have reportedly been evaluated.
- Dataset sepsis labels are not necessarily equivalent to clinically observed onset.
- Explainability does not establish clinical causality.
- The existing README may be outdated.

Do not assume the README accurately represents the latest implementation.

## 6. Phase 0 — Repository and research audit

Complete this phase before introducing enhancements.

Inspect the actual:

- Source code.
- Training pipelines.
- Model implementations.
- Dataset loaders.
- Preprocessing utilities.
- Experiment scripts.
- Configuration files.
- Checkpoints.
- Saved predictions.
- Experiment logs.
- Evaluation metrics.
- Dataset manifests.
- Test suite.
- Dashboard and inference code.

Identify the exact implementation and configuration responsible for the best existing model.

Verify the reported numerical results against actual artifacts.

Determine the exact E0, E1 and E2 configurations rather than assuming their definitions.

Identify which proposed enhancements are already implemented and reuse them wherever possible.

Check for:

- Patient-level leakage.
- Future-information leakage.
- Incorrect imputation or normalization.
- Padding-related evaluation errors.
- Inconsistent prediction targets.
- Inconsistent evaluation populations.
- Threshold selection using test data.
- Incorrect metric definitions.
- Training-inference preprocessing discrepancies.

Distinguish average precision calculated using `average_precision_score` from trapezoidal PR-AUC.

Inspect the reference paper and identify its exact architecture, prediction task, preprocessing and evaluation protocol.

Provide a concise implementation plan, estimated runtime and prioritized task order.

Do not spend excessive time auditing unrelated components.

## 7. Enhancement 1 — Patient-level evaluation

Priority: Critical.

Implement or extend patient-level and early-warning evaluation using existing trained checkpoints and saved predictions wherever possible.

Avoid retraining for this enhancement.

Calculate:

- Patient-level sensitivity.
- Patient-level specificity.
- Patient-level detection rate.
- Alert-event precision.
- False alarms per patient-day.
- Median warning lead time.
- Lead-time interquartile range.
- Proportion of septic patients receiving valid warnings.
- Official PhysioNet 2019 normalized utility score, where applicable.

Requirements:

1. Inspect the official PhysioNet evaluation implementation and label convention.
2. Define the reference event and valid warning window explicitly.
3. Distinguish dataset label onset from clinical sepsis onset.
4. Define alert episodes consistently so consecutive positive predictions are not incorrectly counted as independent alarms.
5. Account for patients who never receive an alert.
6. Define all denominators clearly.
7. Exclude padded and invalid timesteps.
8. Use thresholds selected exclusively on validation data.
9. Do not tune thresholds using historical test results.
10. Report limitations of the selected observation window.
11. Validate calculations using small synthetic test cases.
12. Cross-check official utility calculations against the official implementation.

Produce:

- Patient-level metrics CSV and JSON.
- Model comparison table.
- Warning lead-time distribution figure.
- False-alarm burden comparison.
- Concise methodology description suitable for the journal paper.
- Clearly documented metric definitions.

Do not claim clinical early-warning effectiveness solely from retrospective dataset evaluation.

## 8. Enhancement 2 — Statistical validation

Priority: Critical.

Reuse existing statistical validation utilities wherever possible.

Implement or extend:

- Patient-level bootstrap confidence intervals.
- Paired bootstrap comparisons between models.
- Confidence intervals for AP differences.
- Confidence intervals for relevant AUROC, F1 and patient-level metrics.
- Three-seed consistency reporting.
- Mean and standard deviation across verified runs.

Requirements:

- Resample complete patients rather than independent hourly rows.
- Preserve temporal sequences within each sampled patient.
- Use the same sampled patients for paired model comparisons.
- Use reproducible random seeds.
- Target approximately 1,000 bootstrap resamples where computationally feasible.
- Handle bootstrap samples where a metric is undefined.
- Report the number of valid resamples.
- Avoid claiming statistical superiority when the paired confidence interval includes zero.
- Clearly distinguish patient-sampling uncertainty from variation across training seeds.

Audit historical test-set exposure.

If genuinely untouched patients or an external dataset are available, propose an independent evaluation using a frozen model and threshold.

If independent data is unavailable:

- Do not create a supposedly independent test set from patients already examined during development.
- Do not imply that bootstrapping resolves historical test-set exposure.
- Clearly identify historical test results as exploratory or previously examined.
- Explicitly disclose this limitation in the final report.

Produce:

- Confidence interval tables.
- Paired comparison tables.
- Seed consistency table.
- Publication-quality confidence interval figure.
- Statistical methodology description.
- Supported and unsupported statistical conclusions.

## 9. Enhancement 3 — Clinical feature engineering

Priority: High, subject to training time.

Introduce a small set of clinically meaningful derived features to investigate whether explicit physiological relationships improve the existing time-aware TCN.

Candidate features:

1. Shock Index = Heart Rate / Systolic Blood Pressure.
2. Modified Shock Index = Heart Rate / Mean Arterial Pressure.
3. Pulse Pressure = Systolic Blood Pressure − Diastolic Blood Pressure.
4. BUN-to-Creatinine ratio = BUN / Creatinine.
5. Oxygenation ratio = SpO2 / FiO2.

Verify the availability, units and clinical validity of each candidate before implementation.

Do not blindly implement every candidate if its source variables or units are unsuitable.

Requirements:

- Preserve the original 120-channel representation as a baseline.
- Add the derived features through an optional configuration.
- Maintain backward compatibility with existing checkpoints.
- Use current and past observations only.
- Prevent division by zero and invalid numerical values.
- Handle missing, imputed and stale source measurements appropriately.
- Consider validity indicators if necessary.
- Fit any additional normalization statistics using training patients only.
- Maintain deterministic feature ordering.
- Ensure identical feature construction during training and inference.
- Store enhanced preprocessing artifacts separately.
- Do not overwrite existing artifacts.

Conduct a controlled comparison:

Experiment A: Existing 120-channel time-aware TCN.

Experiment B: Time-aware TCN with clinically derived features.

Keep the following consistent:

- Patient splits.
- Prediction target.
- Observation window.
- Training configuration.
- Evaluation population.
- Random seed.
- Loss function.
- Threshold selection protocol.
- Evaluation metrics.
- Comparable training budget.

Run a smoke test first.

Perform one controlled screening experiment using the existing best configuration.

If the results justify further experiments and sufficient time remains, evaluate additional seeds.

Select the preferred model using validation results only.

Report:

- Average precision.
- AUROC.
- Precision.
- Recall.
- F1-score.
- Accuracy.
- Patient-level metrics where available.
- Absolute and relative AP changes.
- Parameter count.
- Training duration.
- Inference duration.

Do not introduce arbitrary hyperparameter changes to manufacture a performance improvement.

If clinical features fail to improve performance, retain the existing model and report the negative result honestly.

Do not treat any hypothetical AP target as an actual result.

## 10. Enhancement 4 — Reference-inspired TCN comparison

Priority: High, subject to available training time.

Implement a TCN inspired by the reference paper:

"Explainable deep learning for early sepsis detection from ICU time-series data using XAI techniques."

Read the actual paper before implementation.

Extract and document:

- Number of convolutional layers.
- Filter sizes.
- Kernel sizes.
- Dilation rates.
- Activation functions.
- Dropout.
- Pooling.
- Classification head.
- Optimizer.
- Loss function.
- Original prediction task.

The reference paper reportedly uses a window-level classification protocol that differs from our hourly prediction task.

Therefore:

- Adapt its architecture to our causal hourly prediction task.
- Ensure predictions cannot access future observations.
- Replace or adapt global temporal pooling if it would violate hourly causality.
- Clearly document every architectural adaptation.
- If the original implementation is unavailable, describe the model as a reference-inspired adaptation, not an exact reproduction.

Conduct a fair comparison using:

- Identical patient splits.
- Identical prediction targets.
- Identical observation windows.
- Identical causal preprocessing.
- Matched input representations for architectural comparisons.
- Natural class imbalance during evaluation.
- Comparable training budgets.
- Identical metric definitions.
- Consistent threshold selection.

Where feasible, distinguish the effect of architecture from the effect of input representation.

Compare:

- Existing baseline TCN.
- Existing time-aware TCN.
- Reference-inspired TCN.
- Clinically enhanced TCN, if successfully completed.

Report:

- AP.
- AUROC.
- Precision.
- Recall.
- F1-score.
- Accuracy.
- Parameter count.
- Training duration.
- Inference duration.
- Statistical uncertainty where feasible.

Do not directly compare our hourly AP with the reference paper's published window-level F1 or AUROC as evidence of superiority.

Do not reproduce potentially noncausal preprocessing solely to match the paper.

Do not claim that the reference paper contains data leakage unless supported by clear evidence.

If the reference-inspired model performs better, report that result honestly.

Produce a manuscript-ready architecture comparison and experimental results table.

## 11. Documentation synchronization

After completing the experiments, update the documentation on the new development branch only.

Synchronize:

- Actual model architecture.
- Input feature representation.
- Dataset and preprocessing methodology.
- Experiment configurations.
- Verified results.
- Reproduction instructions.
- Dashboard functionality.
- Research limitations.
- New enhancement results.

Clearly distinguish the original project from the journal-enhanced version.

Do not replace verified historical results with hypothetical or unverified values.

## 12. Explicitly excluded work

Do not implement the following unless I explicitly authorize them:

- Transformers.
- Additional attention mechanisms.
- Multi-scale TCN redesign.
- Learnable time-decay mechanisms.
- Extensive rolling-statistics features.
- Probability calibration.
- Large hyperparameter searches.
- New synthetic-data generation methods.
- XGBoost implementation from scratch.
- Major dashboard redesign.
- Unrelated software refactoring.
- Clinical deployment infrastructure.

Existing XGBoost, LSTM and GRU implementations may be reused if their evaluation conditions can be verified and aligned without significant additional effort.

## 13. Testing and regression requirements

After each enhancement, run relevant existing and new tests.

Verify:

- Original model compatibility.
- Original checkpoint loading.
- Input dimensions.
- Feature ordering.
- Patient-level split integrity.
- Training-only preprocessing statistics.
- Missingness preservation.
- Padding exclusion.
- Absence of NaN and infinite values.
- Training-inference preprocessing consistency.
- Causal prediction behavior.
- Dashboard compatibility.
- Checkpoint integrity verification.
- Reproducibility of evaluation results.

Include a causality regression test that modifies future observations and verifies that earlier predictions remain unchanged within numerical tolerance.

Do not weaken existing tests to make new implementations pass.

If an enhancement introduces unresolved regressions, isolate or revert it on the development branch only.

The original project must remain independently functional.

## 14. Experiment management

Store new artifacts separately from existing artifacts.

Suggested directories, adapted to the actual repository structure:

- `results/journal_enhancements/`
- `checkpoints/journal_enhancements/`
- `reports/journal_enhancements/`
- `figures/journal_enhancements/`

Record for every experiment:

- Experiment identifier.
- Git commit hash.
- Dataset manifest.
- Prediction target.
- Input representation.
- Model configuration.
- Random seed.
- Training configuration.
- Evaluation population.
- Threshold selection method.
- Checkpoint location.
- Evaluation metrics.
- Hardware.
- Training duration.
- Experiment status.
- Errors or limitations.

Preserve unsuccessful and negative experiments.

Never cherry-pick results or silently exclude unfavorable runs.

## 15. Journal manuscript deliverables

Generate publication-ready material incrementally.

Required outputs:

### Tables

1. Dataset characteristics and patient split.
2. Model architecture and input representation.
3. Existing E0/E1/E2 ablation results.
4. Clinical feature ablation.
5. Reference-inspired model comparison.
6. Patient-level evaluation.
7. Statistical confidence intervals.
8. Three-seed consistency.
9. Computational efficiency comparison.

Only generate tables supported by verified results. Mark unavailable experiments explicitly.

### Figures

Where supported by actual results, generate:

- Model architecture diagram.
- Precision-recall curves.
- ROC curves.
- Model AP comparison.
- Confidence interval comparison.
- Warning lead-time distribution.
- False-alarm burden comparison.
- Representative prediction timeline.
- Representative feature-sensitivity visualization.

Use consistent, professional academic styling, readable labels and high-resolution exports.

Prefer vector PDF or SVG and 300-DPI PNG where appropriate.

### Manuscript supporting text

Generate concise, factual descriptions for:

- Research contribution.
- Dataset.
- Preprocessing.
- Model architecture.
- Clinical feature engineering.
- Experimental setup.
- Evaluation metrics.
- Statistical methodology.
- Results.
- Discussion.
- Limitations.
- Reproducibility.

Clearly separate verified findings from interpretations.

Do not invent references or citations.

Do not claim guaranteed journal acceptance.

## 16. Final enhancement report

Create:

`JOURNAL_ENHANCEMENT_REPORT.md`

Include:

1. Original project status.
2. Original verified results.
3. Repository backup and recovery details.
4. Enhancements completed.
5. Enhancements unsuccessful or deferred.
6. Before-versus-after model comparison.
7. Clinical feature ablation.
8. Reference-inspired architecture comparison.
9. Patient-level warning metrics.
10. Statistical validation.
11. Training and inference costs.
12. Test results.
13. Reproducibility instructions.
14. Remaining limitations.
15. Supported research claims.
16. Claims that are not supported.
17. Recommended final model.
18. Recommended manuscript framing.
19. Locations of all tables, figures and experiment artifacts.
20. Total actual implementation and experiment time.

Recommend a final model based on verified validation performance, statistical reliability and experimental fairness, not simply architectural complexity.

## 17. Execution priority and deadline fallback

Execute in the following order:

Phase 0: Backup and repository audit.

Phase 1: Patient-level evaluation using existing checkpoints.

Phase 2: Statistical validation using existing predictions.

Phase 3: Clinical feature engineering and controlled training.

Phase 4: Reference-inspired TCN implementation and controlled training.

Phase 5: Regression testing, documentation and manuscript deliverables.

If reference-model training is more feasible than clinical-feature training, you may adjust the order of Phases 3 and 4 after estimating their runtimes.

If time becomes limited:

- Complete patient-level evaluation first.
- Complete statistical validation.
- Preserve all verified existing results.
- Complete whichever new training experiment is realistically achievable.
- Defer unfinished experiments.
- Generate all available manuscript-ready materials.
- Freeze the project before the deadline.

Do not start expensive experiments that cannot reasonably finish before the deadline.

## 18. Scientific integrity requirements

Never:

- Fabricate experimental results.
- Confuse validation and test metrics.
- Present hypothetical improvements as measured improvements.
- Claim clinical validation without clinical evidence.
- Claim universal superiority.
- Claim that attention improves performance unless verified.
- Hide negative results.
- Misrepresent an adapted architecture as an exact reproduction.
- Claim independent validation on previously examined patients.
- Guarantee journal acceptance.

The goal is a scientifically defensible, reproducible experimental study with modest but meaningful improvements.

Begin by inspecting the repository and creating the verified backup. Then proceed with the prioritized enhancements.

Work autonomously on routine, reversible implementation decisions. Ask for approval only when a decision involves destructive operations, remote repository changes, substantial additional computational cost, external data acquisition or a major deviation from the agreed scope.

# Additional Instructions — Token Efficiency, Resource Management and Persistent Context

Treat these instructions as an extension of the previously provided master prompt. All original implementation requirements, Git safety constraints, scientific integrity requirements and deadlines remain applicable.

## 1. Create persistent project context files

After establishing the isolated journal-enhancements workspace, automatically create the following Markdown files within it:

### JOURNAL_TASK.md

- Save the complete original master prompt.
- Include all subsequent instructions.
- Preserve the implementation scope, priorities, exclusions, deadlines and acceptance criteria.
- Use this file as the authoritative task specification.

### PROGRESS.md

Maintain a concise, continuously updated record of:

- Current implementation phase.
- Completed tasks.
- Pending tasks.
- Modified files.
- Verified experimental results.
- Tests passed and failed.
- Known issues and blockers.
- Next immediate action.
- Remaining time budget.

Update this file after every meaningful implementation milestone.

### PROJECT_CONTEXT.md

Create a compact technical reference containing:

- Repository structure.
- Important source files and their responsibilities.
- Existing model architecture.
- Training and evaluation entry points.
- Dataset and checkpoint locations.
- Existing reusable utilities.
- Verified baseline results.
- Relevant configuration parameters.
- Important technical constraints.

Avoid duplicating entire source files or large logs.

### EXPERIMENT_TRACKER.md

Maintain a record of:

- Experiment identifiers.
- Model configurations.
- Random seeds.
- Training status.
- Verified metrics.
- Runtime.
- Checkpoint and result locations.
- Failed and deferred experiments.
- Relevant experimental conclusions.

### DECISIONS.md

Record significant technical and scientific decisions, including:

- Why an implementation approach was selected.
- Alternatives considered.
- Assumptions made.
- Deviations from the original plan.
- Research limitations.
- Reasons for deferring experiments.

Create these files automatically. Do not ask me to create or maintain them manually.

Do not modify the original harish working directory to create these files.

## 2. Context and token optimization

Minimize unnecessary context consumption without compromising implementation reliability.

- Inspect only files relevant to the current task.
- Use targeted searches instead of repeatedly scanning the entire repository.
- Reuse information already recorded in PROJECT_CONTEXT.md.
- Do not repeatedly read unchanged source files unless verification requires it.
- Avoid loading complete datasets, large JSON files, checkpoints or full experiment logs into model context.
- Use scripts to extract relevant statistics from large artifacts.
- Summarize command outputs.
- Inspect detailed logs only when investigating specific errors.
- Avoid repeating the master prompt in conversational responses.
- Keep status updates concise.
- Avoid unnecessary code generation, documentation duplication and unrelated refactoring.

Persistent Markdown files should be concise and structured. Do not allow them to become excessively large or repetitive.

## 3. Context recovery and session continuity

Ensure the project can be resumed efficiently if the current conversation becomes too long, undergoes context compaction or needs to be restarted.

Before finishing each implementation phase:

- Update PROGRESS.md.
- Update EXPERIMENT_TRACKER.md.
- Record important decisions.
- Record the next actionable step.
- Save relevant artifacts.
- Create a meaningful Git commit when appropriate.

If context is compacted or a new session is started, recover the necessary context from the persistent Markdown files instead of performing another complete repository audit.

The project must be resumable without requiring me to explain the entire project again.

## 4. Computational resource efficiency

- Reuse existing checkpoints and saved predictions whenever scientifically valid.
- Avoid unnecessary model retraining.
- Reuse existing preprocessed datasets.
- Avoid duplicating large datasets.
- Use existing preprocessing caches where compatible.
- Detect available CPU, GPU, memory and disk resources.
- Use appropriate hardware acceleration where supported.
- Estimate training runtime before launching full experiments.
- Run short smoke tests before expensive training.
- Avoid extensive hyperparameter searches.
- Avoid excessive parallel training that could exhaust memory or reduce performance.
- Save training logs and checkpoints incrementally.
- Support safe experiment recovery where practical.
- Avoid restarting successful experiments unnecessarily.

Do not reduce experimental validity merely to save computational resources.

## 5. Efficient debugging and testing

- Run targeted tests after individual changes.
- Run the complete regression suite before the final project freeze.
- Investigate errors systematically.
- Avoid repeatedly attempting the same unsuccessful solution.
- If multiple debugging attempts fail, document the blocker and consider a simpler alternative.
- Do not weaken tests or bypass scientific safeguards.
- Avoid repeatedly running expensive tests when the relevant code has not changed.

## 6. Time-budget management

The original development deadline remains:

**26 December 2026, 12:00 PM IST.**

Continuously consider the remaining time before starting new experiments.

Prioritize:

1. Repository safety and backup.
2. Verification of existing results.
3. Patient-level evaluation.
4. Statistical validation.
5. Clinical feature engineering.
6. Reference-inspired TCN comparison.
7. Regression testing.
8. Manuscript-ready results and documentation.

If time or resources become limited, defer lower-priority experiments instead of compromising the stability of the project or delaying the manuscript.

## 7. Communication efficiency

Work autonomously on routine implementation decisions.

Do not request confirmation for every minor change.

Only interrupt me when:

- A destructive operation requires approval.
- A remote Git operation requires approval.
- An essential resource is unavailable.
- A major scientific or architectural decision is necessary.
- An experiment requires substantial additional computational resources.
- A serious blocker threatens the deadline.

Provide concise progress updates containing:

- What was completed.
- Important verified results.
- Tests performed.
- Current blockers.
- Next action.

Store detailed technical explanations in the appropriate Markdown files rather than repeatedly presenting them in the conversation.

## 8. Usage-limit contingency



## Subsequent user steering

> dont waste time searching for anything locally. the harish branch in git has all the files. pull it locally and overwrite the existing file and continue the work

Fetched authoritative remote harish into the independent clone and use that checkout. Kept the pre-existing original D: repository intact, as subsequently confirmed to the user when asked whether the Git repository would be affected. Use only the known D: data path for data not tracked by Git. No pushes or original checkout writes.
