# Analysis provenance and limitations

- Archived model results are supplied from the original study runs. A separate clean computational rerun of the primary 300-tree EEG/EOG Random Forest comparison was completed afterward and is archived as `results/n1_peerj_final_reproduction.zip`.
- Participant grouping uses identifiers such as `SC400` and `ST701`; `ST701` contributes two recording nights and must not cross a train/test fold.
- The primary comparison uses `GroupKFold(n_splits=5)` with fixed `RandomForestClassifier(n_estimators=300, max_depth=20, min_samples_split=5, min_samples_leaf=2, class_weight="balanced", random_state=42)`.
- The temporal model uses the current 22 EEG/EOG features and 22 features from each of two preceding epochs, with two availability flags. Missing past epochs are filled with the current feature block; a missingness flag accompanies each block.
- Predecessors are verified by equality of the original 30-second epoch indices, not mere adjacency in a filtered feature matrix. This check passed for all 51 recordings.
- Reconstructed annotations showed 110,859/110,859 epochs with full scored coverage. This check does not validate original human scoring correctness.
- The SC EMG is an approximately 1 Hz processed envelope, unlike the 100 Hz ST EMG. Their FFT-band features are therefore not directly comparable; the primary temporal comparison excludes them.
- Initial feature extraction chooses first matching signal channel; the channel selection was not independently checked for all 51 PSG headers.
- FFT absolute power is a sum of positive-frequency squared coefficients, not a calibrated PSD. No independent preprocessing equivalence check is claimed.
- The 50-participant corpus informed multiple model choices and exploratory analyses. Cross-validation does not create a fresh confirmatory sample.
- Clinical report estimates such as sleep efficiency, latency or total sleep time were not validated against full-night time-in-bed definitions.
- Source-colab versions and exact installation environment were not recorded; the environment list describes dependencies, not a strict lock file.

## LSTM benchmark and frozen within-dataset confirmation completed

- The historical LSTM pilot in the 43-page original document reported 72.4% validation accuracy, versus 91.2% for its RF comparison. Original training artifacts and participant-disjoint validation details are not available, and earlier architecture descriptions conflict. These results are reported as historical context only.
- The new LSTM test uses the 22 EEG/EOG engineered features, the same verified predecessor indices, five outer participant-grouped folds and participant-disjoint inner selection of epoch count; final networks are retrained on all outer training people. Original raw-waveform model replication is not claimed. A complete five-fold LSTM experiment is archived in `results/n1_lstm_grouped_results.zip` (50 participants; 110,859 held-out epochs). The network uses two recurrent 128-unit layers; inner participant-disjoint selection chose training epochs; outer training participants were refitted before evaluation. The contextual LSTM achieved 0.844072 accuracy, 0.718605 macro-F1 and 0.400000 N1 F1; the contextual RF achieved 0.859867, 0.726393 and 0.394349 respectively. These were compared on the same held-out records. The small LSTM N1 F1 lead is not conclusive; full sample was previously explored.
- The unused-cohort notebook specifies 15 untouched SC and five untouched ST individuals by a fixed SHA-256 hash rule before examining performance. It trains current-epoch and previous-two-epoch 300-tree RF models on the full original 50 people and evaluates the new people without tuning. All selected recordings were evaluated; no substitutions were made. The archived data confirm 45,808 holdout epochs and pooled N1 F1 rising from 0.313462 to 0.366475.
- The unused-cohort workflow was executed for all 20 selected EDF recordings after an endpoint duration bug was fixed. Both Random Forest models were trained on the original 50 people only. The original result ZIP contains all 20 participant metrics and predictions. For the full holdout results see `results/INDEPENDENT_CONFIRMATION_README.md`. No fresh independent end-to-end rerun has been performed for the released code.
- The subject cohort is independent within Sleep-EDF, but it is not a different hospital, dataset, or prospectively recruited validation sample.

## Final clean-computation verification (completed)

The researcher executed `notebooks/10_final_clean_reproduction.ipynb` using the stored feature matrix and the verified timing archive. Its 300-tree EEG/EOG comparisons reproduced all ten pooled original results to floating-point accuracy (max difference 5.55e-17). The archive records input SHA-256 hashes and package versions, plus full out-of-fold predictions. The run is documented in `results/FINAL_REPRODUCTION_README.md`. An independently computed check of the archived predictions also matched the pooled tables. This does **not** independently certify the raw EDF feature-extraction pipeline or reproduce the LSTM/holdout analyses in the clean rerun.
