# Frozen unused-participant Random Forest confirmation

The original 50 Sleep-EDF participants were used for development and model comparison. An independent **participant** holdout was selected deterministically from the same database after model settings were frozen. There is no claim of independent-dataset or external-hospital validation.

- Selection: fixed seed `20261108-n1-confirmation-v1`, SHA-256 rank; 15 SC and five ST distinct participants, one PSG night each.
- Models: 300-tree Random Forests fit on all 50 development people only. Inputs: 22 current EEG/EOG features versus 68 dimensions (current + two verified predecessors + two presence flags).
- Test data: 20 preselected individuals; 20 recordings; 45,808 scored 30-second epochs, of which 41,143 were SC and 4,665 ST. All selected recordings passed extraction after correcting the sample-count endpoint calculation.
- No selection/replacement or model tuning based on the 20 holdout individuals' outcomes.

## Pooled and protocol-specific results

| Model / protocol | Accuracy | Macro-F1 | N1 precision | N1 recall | N1 F1 |
|---|---:|---:|---:|---:|---:|
| Current / all | 0.864347 | 0.695629 | 0.327594 | 0.300499 | 0.313462 |
| Previous two / all | **0.877729** | **0.726650** | **0.362307** | **0.370740** | **0.366475** |
| Current / SC | 0.876917 | 0.684035 | 0.315076 | 0.271137 | 0.291460 |
| Previous two / SC | 0.888875 | 0.719775 | 0.342707 | 0.349368 | 0.346006 |
| Current / ST | 0.753483 | 0.661515 | 0.378440 | 0.474138 | 0.420918 |
| Previous two / ST | 0.779421 | 0.705822 | 0.475275 | 0.497126 | 0.485955 |

The temporal model gained 613 correct classifications overall and 169 true N1 classifications. It also generated 86 additional false N1 predictions in this holdout, so precision and recall must both be reported.

## Participant-level paired differences

| Metric | Participant-average change | 95% participant bootstrap interval | Improved people |
|---|---:|---:|---:|
| Accuracy | +0.015407 | +0.010519 to +0.020705 | 19/20 |
| Macro-F1 | +0.029519 | +0.016468 to +0.041711 | 17/20 |
| N1 F1 | +0.063572 | +0.040485 to +0.086941 | 16/20 |
| N1 precision | +0.061872 | +0.025495 to +0.100607 | 14/20 |
| N1 recall | +0.067182 | +0.035995 to +0.100354 | 15/20; four worsened, one unchanged |

The intervals summarize mean **per-person** differences from 10,000 bootstrap resamples, and do not equal intervals for the difference in pooled metrics.

## Files and reproducibility

`n1_independent_cohort_results.zip` contains:

- `preselected_holdout_manifest.json`: exact frozen subject/recording selection;
- `download_and_extraction_status.json` and `new_recording_audit.csv`: channel selection, recording quality and extraction status;
- `evaluation_metadata.json`: fixed model settings and train/holdout counts;
- `summary.csv`, `per_participant.csv`, and `paired_participant_bootstrap.csv`;
- `independent_predictions.npz`: original labels, participant IDs, original epoch positions and two model predictions;
- `confusion_RF_current.csv` and `confusion_RF_previous_two.csv`.

The original Colab run encountered false failures on the final complete scored window when recording duration was calculated using `raw.times[-1]`. The published notebook now uses `raw.n_times / sfreq` to determine the number of complete seconds. Model settings and preselected subjects were not changed. MNE annotation-clipping warnings may still occur for annotations that extend beyond the available PSG samples. The quality checks apply to the retained epochs.

The archived numbers were recomputed from the ZIP's predictions during repository preparation, but the entire feature-extraction and model-training experiment has not been independently rerun in a fresh environment. Both cohorts are from Sleep-EDF, so generalization to other health systems remains untested.
