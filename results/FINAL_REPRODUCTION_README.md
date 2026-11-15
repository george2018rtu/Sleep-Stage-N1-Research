# Final clean reproduction of primary model results

The completed experiment is archived in `n1_peerj_final_reproduction.zip`, supplied by the author after running `notebooks/10_final_clean_reproduction.ipynb` in Google Colab on 9 November 2026. It retrains the 300-tree current-epoch and previous-two-epoch Random Forest models using the existing 50-participant feature dataset and independently reconstructed epoch indices.

## Verification

- All 10 compared pooled metrics (accuracy, macro-F1, N1 precision, N1 recall, and N1 F1 for each model) match the original robustness archive; maximum absolute metric discrepancy: **5.55 × 10^-17**.
- The archive contains all **110,859 out-of-fold predictions**, representing **50 distinct participants and 51 recordings**.
- Pooled current-epoch model: accuracy **0.842178**, macro-F1 **0.696330**, N1 F1 **0.342742**.
- Pooled previous-two model: accuracy **0.859867**, macro-F1 **0.726393**, N1 F1 **0.394349**.
- We independently recalculated every pooled metric from the archived out-of-fold predictions and found exact numerical agreement with `summary.csv`.
- The SHA-256 hashes stored in the run report matched the actual uploaded input archives (checked during package preparation).
- Recorded environment: Python 3.13.18, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1.

## What is not established

This is a **clean computational rerun from previously extracted features**, not a new independent participant cohort and not an independent end-to-end verification of raw EDF feature extraction. The separate fixed 20-person confirmation is documented in `n1_independent_cohort_results.zip`. Training choices for the exploratory 50-person corpus were developed after multiple prior evaluations; this remains exploratory evidence.

See `final_reproduction_report.json`, `comparison_with_original.csv`, and `out_of_fold_predictions.npz` inside the ZIP for the primary evidence. The results are descriptive and do not constitute journal acceptance or peer review.
