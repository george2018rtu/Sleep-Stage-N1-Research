# Preserving N1 in automated sleep staging

Reproducibility materials for an exploratory study of five-class sleep-stage classification using handcrafted EEG/EOG features and verified preceding 30-second physiological context in the Sleep-EDF Expanded database.

## Main comparison

| Metric | EEG/EOG current epoch | Current + previous two verified epochs |
|---|---:|---:|
| Accuracy | 0.842178 | 0.859867 |
| Macro-F1 | 0.696330 | 0.726393 |
| N1 precision | 0.358946 | 0.419657 |
| N1 recall | 0.327937 | 0.371920 |
| N1 F1 | 0.342742 | 0.394349 |

Five `GroupKFold` participant-held-out folds evaluated 50 distinct participants, 51 recordings and 110,859 annotated 30-second epochs. The current-epoch model used 22 EEG/EOG features; the temporal model used those features plus the previous two time-aligned feature vectors and two predecessor-availability flags (68 total).

The 50-participant comparisons are **exploratory** because several candidate approaches were evaluated on this same development corpus. A matched LSTM model-family benchmark was also completed. A frozen Random Forest comparison on 20 previously unused **Sleep-EDF participants** has now separately confirmed the temporal-context benefit (details below). This is not validation on a different dataset or clinical site.

**Target journal:** [PeerJ](https://peerj.com/), multidisciplinary journal, with a sleep-physiology and health interpretation. This repository does not represent PeerJ Computer Science submissions.

**Historical LSTM:** The original 10-recording paper reports an LSTM pilot validation accuracy of 72.4% versus 91.2% for an earlier Random Forest. These historical results used a different validation approach and therefore cannot be directly compared with the current participant-grouped experiments.


## Matched LSTM benchmark (completed)

The five-fold participant-grouped LSTM comparison uses the same 22 engineered EEG/EOG features and verified predecessor indices as the primary Random Forest analyses. Both a one-step LSTM comparator and a three-step LSTM (two predecessors + current epoch) were trained with participant-disjoint inner selection of training epochs. This is **not** a reconstruction of the historical raw-waveform LSTM pilot.

| Model | Accuracy | Macro-F1 | N1 precision | N1 recall | N1 F1 |
|---|---:|---:|---:|---:|---:|
| RF current | 0.842178 | 0.696330 | 0.358946 | 0.327937 | 0.342742 |
| RF previous two | **0.859867** | **0.726393** | **0.419657** | 0.371920 | 0.394349 |
| LSTM current | 0.830993 | 0.688905 | 0.319586 | 0.367479 | 0.341863 |
| LSTM previous two | 0.844072 | 0.718605 | 0.350350 | **0.466046** | **0.400000** |

The temporal LSTM improves on the one-step LSTM (N1 F1 +0.0581 pooled) but does not outperform the temporal RF on accuracy or macro-F1. Its higher N1 recall comes with lower precision, and its small pooled N1 F1 lead over the temporal RF is not decisive (participant-mean difference +0.0197, descriptive 95% bootstrap interval -0.0085 to +0.0490). Archived metrics, five fold scores, out-of-fold predictions, the inner-validation history, and configuration appear in `results/n1_lstm_grouped_results.zip`.

## Frozen independent-participant confirmation (completed)

Two Random Forest variants were trained once on the original 50 people using the same 22 current-only and 68 current-plus-predecessor EEG/EOG features. A fixed SHA-256 selection rule identified 20 new people (15 SC, five ST) before inspecting their outcomes. No test participant was used for training or tuning.

| Metric | RF current | RF previous two |
|---|---:|---:|
| Accuracy | 0.864347 | **0.877729** |
| Macro-F1 | 0.695629 | **0.726650** |
| N1 precision | 0.327594 | **0.362307** |
| N1 recall | 0.300499 | **0.370740** |
| N1 F1 | 0.313462 | **0.366475** |

All 20 selected recordings passed extraction (45,808 scored epochs). Accuracy improved in 19/20 participants; N1 F1 improved in 16/20. The paired mean participant N1 F1 gain was +0.063572 (descriptive 95% bootstrap CI +0.040485 to +0.086941). The new group shares the original public dataset and is **not** an external-hospital validation sample. Complete predictions and the fixed selection manifest are in `results/n1_independent_cohort_results.zip`; see `results/INDEPENDENT_CONFIRMATION_README.md`.


## Final clean computational reproduction (completed)

On 9 November 2026, the primary 300-tree EEG/EOG Random Forest models were retrained from the saved 50-person features and timestamp-verified epoch indices. **All ten pooled metrics matched the original archive** to floating-point precision (maximum absolute discrepancy 5.55 × 10^-17). All 110,859 out-of-fold predictions were saved and independently checked against the summary table. The uploaded input hashes match the run report. See `results/n1_peerj_final_reproduction.zip` and `results/FINAL_REPRODUCTION_README.md`.

**Scope:** This supports computational reproducibility from the saved feature matrix, not independent validation of raw PSG extraction. The frozen 20-person holdout is a separate experiment.

## Notebooks

| File | Purpose | Status |
|---|---|---|
| `01_dataset_construction.ipynb` | Source data download and original 33-feature extraction | Original exploratory extraction |
| `02_edf_channel_header_audit.ipynb` | Native channel-header sampling and unit review | Ten-recording check |
| `03_n1_decision_rule_nested_cv.ipynb` | Nested selection of N1 decision multiplier | Exploratory comparison |
| `04_temporal_context_pilot.ipynb` | Row-neighbor temporal pilot | Superseded by verified timing |
| `05_epoch_alignment_verified_temporal.ipynb` | Reconstruct timestamp-aligned epoch indices | Passed 51/51 labels |
| `06_primary_eeg_eog_temporal_robustness.ipynb` | Primary EEG/EOG-only temporal comparison | Primary reported comparison |
| `07_annotation_coverage_audit.ipynb` | Coverage and stage-label reconstruction | Passed 110,859 epochs |
| `08_participant_grouped_lstm.ipynb` | Fair feature-sequence LSTM comparison on the same GroupKFold participants | Full five-fold evaluation completed; archive in results/ |
| `10_final_clean_reproduction.ipynb` | Clean refit of primary EEG/EOG Random Forest models and automatic archived-metric check | Completed; 10/10 pooled metrics reproduced |
| `09_unused_participant_confirmation.ipynb` | Frozen Random Forest comparison on 20 unused Sleep-EDF participants | Frozen cohort completed; boundary fix applied; full archive in results/ |

The notebooks preserve executed numerical algorithms, constants and data-handling logic. Markdown headings, explanations, execution outputs and Python source comments have been cleaned for public release. The matched LSTM and independent-participant holdout evaluations were executed by the researcher; their original archived outputs were not regenerated during repository packaging.

## Reproduction order

1. Obtain the source EDF recordings from [PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/) and follow `01_dataset_construction.ipynb`, including all batches, or obtain the separately archived combined `.npz` representation.
2. Run `05_epoch_alignment_verified_temporal.ipynb` on the feature file. It reconstructs and tests genuine epoch adjacency and writes `n1_verified_temporal_results.zip`.
3. Run `06_primary_eeg_eog_temporal_robustness.ipynb` with the feature `.npz` and verified temporal result ZIP. The final outputs should be compared with `results/n1_eeg_eog_robustness_results.zip`.
4. Use `07_annotation_coverage_audit.ipynb` to check coverage independently. Other notebooks and scripts preserve earlier development and sensitivity analyses.
5. Run `08_participant_grouped_lstm.ipynb` using the three existing input archives to obtain a fair neural-network benchmark. This is a new engineered-feature LSTM comparison, not the historical raw-waveform pilot.
6. Use `09_unused_participant_confirmation.ipynb` to obtain a fixed, untouched sample of 15 SC and five ST participants, download the raw PSG/hypnograms to temporary Colab storage, and evaluate the **already frozen** 22- versus 68-feature Random Forests without refitting on the new people. Report every failed selected recording. This is completed independent-participant confirmation within the same source dataset, not an external-site study. Compare results with `results/n1_independent_cohort_results.zip`.

**Execution requirements:** Python 3 in Google Colab, plus the packages in `requirements.txt`. Original exploratory Colab package versions were not logged. The completed final clean rerun reports Python 3.13.18, NumPy 2.4.6, pandas 2.2.3 and scikit-learn 1.6.1. A clean computational reproduction from the saved feature matrix was completed on 9 November 2026; an independent end-to-end raw EDF extraction rerun has not been performed.

## Repository structure

- `notebooks/`: cleaned public-facing Google Colab notebooks.
- `scripts/`: earlier analysis scripts, with non-executable comments removed. The nine-participant script assumes the original pilot variables exist in memory.
- `metadata/`: feature schema and 51-recording/50-participant manifest.
- `results/`: archived model results, new frozen-holdout predictions, clean reproducibility report and evaluation manifests.
- `data/`: source dataset access and derived data-release guidance.
- `REFERENCES.md`: citation links for main published methodology.
- `SUBMISSION_POLICY_CHECKLIST.md`: outstanding human approval, disclosure and venue checks.

## Source data and provenance

Original recordings: Sleep-EDF Database Expanded v1.0.0, DOI [10.13026/C2X676](https://doi.org/10.13026/C2X676). Source license: Open Data Commons Attribution License v1.0. Dataset-specific publications and the PhysioNet papers are cited in `REFERENCES.md`. No original PSG waveforms are stored in this repository.

The study’s original feature extraction selects the first EEG and EOG channel found by name, uses FFT-based unnormalized absolute band sums, and includes native EMG sampling differences between SC (processed 1 Hz envelope) and ST (100 Hz EMG). The primary EEG/EOG temporal comparison excludes EMG but does not constitute an independent raw-signal extraction audit.

## Citation and license

The sole human author is an independent researcher. Citation information is provided in CITATION.cff. The original code in this repository is released under the MIT License. Reuse of underlying PhysioNet data remains subject to its original terms.

Generative AI was used to assist in coding, analysis interpretation and manuscript drafting/editing; authorship and final scientific responsibility remain with the human author.

## Publication and final clean reproduction

`notebooks/10_final_clean_reproduction.ipynb` refits the primary five-fold EEG/EOG models with the archived settings and compares the newly generated pooled metrics to the original reported results. Its final ZIP records environment versions and SHA-256 input hashes. The author completed this clean saved-feature computation on 9 November 2026: ten of ten pooled metrics matched the original results (max absolute difference 5.55 × 10^-17). The run archive and its environment report are in `results/n1_peerj_final_reproduction.zip`. This is not an independent raw EDF extraction audit.

The independent 20-person holdout and LSTM analyses already have completed original result archives; this additional notebook does **not** rerun those expensive experiments. They have their own preserved source notebooks and predictions. `scripts/06_verify_archived_predictions.py` checks consistency between the saved predictions and archived summary tables, and rejects any overlap between development and confirmation participants when supplied the feature matrix locally.

**Important:** This repository is a research reproducibility package, not a clinical product and not an independently reproduced raw-signal pipeline.

## Dataset attribution

The derived feature matrix `sleep_staging_combined_50people.npz` was generated from the Sleep-EDF Database Expanded, version 1.0.0, hosted by PhysioNet.

Original dataset: https://physionet.org/content/sleep-edfx/1.0.0/

Original dataset DOI: https://doi.org/10.13026/C2X676

Original dataset license: Open Data Commons Attribution License v1.0 (ODC-By 1.0): https://physionet.org/content/sleep-edfx/view-license/1.0.0/

The derived file contains handcrafted sleep-staging features and reference labels rather than original PSG waveforms. The repository's MIT License applies to the original code and does not replace the source dataset's license.

## Extended Reproducibility and Verification

The final manuscript includes additional experiments and verification procedures:

- **Randomized predecessor controls:** Ten randomization seeds (42–51), with a mean N1 F1 of 0.3263 compared with 0.3943 for correctly aligned physiological context.
- **Recording-duration audit:** Verified that the corrected duration calculation preserves all 110,859 development epochs and reference-stage labels.
- **Confirmation feature audit:** Independent numerical feature extraction across all 20 confirmation recordings reproduced every archived prediction for both Random Forest models.
- **Temporal controls:** Majority-vote smoothing, Hidden Markov Model smoothing, centered physiological context, and retrospective Wake trimming.
- **Stage-specific performance:** Complete precision, recall, F1 scores, and reference-stage support for both cohorts.

The additional scripts are available in `scripts/`, with corresponding results in `results/`. The software environment is documented in `requirements-v19-lock.txt`.

Both cohorts originate from Sleep-EDF Expanded; the confirmation experiment does not constitute external-dataset validation.