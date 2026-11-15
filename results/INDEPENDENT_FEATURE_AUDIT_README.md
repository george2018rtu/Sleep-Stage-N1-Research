# Independent EEG/EOG feature audit

The saved 50-person development features were independently recalculated from the source Sleep-EDF Expanded EDFs using direct EDF decoding and NumPy FFT. All 51 source-file SHA-256 checksums matched the published files. This verification does not include independent re-extraction of the separate 20-person holdout.

Across **110,859 development epochs**, **2,438,898 EEG/EOG values** were checked. Forty-one of 51 recordings matched all 22 feature values within the defined tolerances. In the other ten recordings (all ST), **304 values across 38 epochs** differed. All 304 differences concerned the eight relative EEG/EOG band-power features. All time-domain features and absolute FFT band powers matched.

The saved matrix independently contains exactly 38 epochs with both EEG and EOG total extracted band-power sums below **1e-30**, with the same affected-recording counts as the differences in the numeric audit. Every supplied mismatch example is from one of these near-flat epochs. These findings are consistent with numerical instability in power ratios for near-zero signals. This is a **qualified audit**, not an exact all-features pass; original mismatches and data are preserved unchanged.

A **post hoc, prediction-only sensitivity check** excluded the 38 near-flat epochs and every retained epoch one or two exact 30-second steps afterward, when the low-signal features could have entered a temporal predictor. This removed 48 of 110,859 out-of-fold prediction rows. Current-epoch N1 F1 stayed **0.3427** and contextual N1 F1 stayed **0.3943** to four decimal places. Full metrics are in `prediction_only_sensitivity.csv`. The models were not retrained; these results do not establish the effects of removing low-signal epochs during model fitting.

The low-power threshold was used for post hoc numerical diagnosis, not selected in a prespecified confirmatory analysis. The source EDF extraction remains unverified for the 20-person holdout; the accuracy of human sleep staging and clinical reporting was not evaluated here.
