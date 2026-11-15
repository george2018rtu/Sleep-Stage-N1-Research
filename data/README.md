# Dataset access

Raw PSG and hypnogram recordings originate from [Sleep-EDF Expanded v1.0.0](https://doi.org/10.13026/C2X676), released by PhysioNet under Open Data Commons Attribution License v1.0.

The combined 50-participant feature matrix (`sleep_staging_combined_50people.npz`, approximately 27 MB) is **not** committed to this code repository. This avoids an oversized web upload and separates the original public data from the project’s derived data. It must be supplied to the Colab notebooks or published separately in a citable data archive.

Run `notebooks/01_dataset_construction.ipynb` to reconstruct the original representation, including its documented limitations. Reconstructed features should be checked against the archived feature schema and recording manifest.

A separate derived-data release can be provided subject to attribution and the source database’s applicable reuse terms. The notebooks' results archives under `results/` are derived research outputs, not original raw polysomnography.

A separate prepared release archive is available as `SleepStaging_N1_Derived_Features_Data_Release.zip`; it is not part of the GitHub-ready code archive.

For local archive-integrity verification, place the derived NPZ at `data/sleep_staging_combined_50people.npz` and run `python scripts/06_verify_archived_predictions.py`. The file is intentionally ignored by Git.
