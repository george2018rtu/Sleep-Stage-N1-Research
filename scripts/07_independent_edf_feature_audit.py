"""Independent numerical audit of saved EEG/EOG features against PhysioNet EDF signals."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://physionet.org/files/sleep-edfx/1.0.0/"
FEATURE_KINDS = ("mean", "std", "var", "delta_abs", "theta_abs", "alpha_abs", "beta_abs", "delta_rel", "theta_rel", "alpha_rel", "beta_rel")
REL_TOL = 1e-5
ABS_TOL = np.array(([1e-11, 1e-11, 1e-15] + [1e-10] * 4 + [1e-6] * 4) * 2, dtype=np.float64)


def text_field(raw):
    return raw.decode("latin-1").strip().replace("\x00", "")


def edf_header(path):
    with open(path, "rb") as f:
        h = f.read(256)
        if len(h) != 256 or text_field(h[:8]) != "0":
            raise ValueError("The file does not have a valid EDF fixed header")
        n_sig = int(text_field(h[252:256]))
        header_bytes = int(text_field(h[184:192]))
        n_records = int(text_field(h[236:244]))
        rec_seconds = float(text_field(h[244:252]))
        if n_sig <= 0 or n_records <= 0 or rec_seconds <= 0 or header_bytes != 256 + 256 * n_sig:
            raise ValueError("Unsupported EDF channel count, duration, or header length")
        sh = f.read(256 * n_sig)
        if len(sh) != 256 * n_sig:
            raise ValueError("Incomplete EDF signal header")
    fields = (("label", 16), ("transducer", 80), ("unit", 8), ("pmin", 8),
              ("pmax", 8), ("dmin", 8), ("dmax", 8), ("prefilter", 80),
              ("samples", 8), ("reserved", 32))
    pos = 0
    channels = [dict() for _ in range(n_sig)]
    for name, width in fields:
        for j in range(n_sig):
            channels[j][name] = text_field(sh[pos + j * width: pos + (j + 1) * width])
        pos += n_sig * width
    for channel in channels:
        for key in ("pmin", "pmax", "dmin", "dmax"):
            channel[key] = float(channel[key])
        channel["samples"] = int(channel["samples"])
    samples_per_rec = sum(c["samples"] for c in channels)
    expected_size = header_bytes + 2 * samples_per_rec * n_records
    actual_size = os.path.getsize(path)
    if expected_size != actual_size:
        raise ValueError(f"EDF data size mismatch: expected {expected_size}, found {actual_size}")
    return dict(channels=channels, n_records=n_records, rec_seconds=rec_seconds,
                header_bytes=header_bytes, samples_per_rec=samples_per_rec)


def volts_multiplier(unit):
    normalized = unit.strip().lower().replace("μ", "u").replace("µ", "u").replace(" ", "")
    if normalized not in {"uv": 1e-6, "mv": 1e-3, "v": 1.0}:
        raise ValueError(f"Unknown EEG/EOG physical dimension: {unit!r}")
    return {"uv": 1e-6, "mv": 1e-3, "v": 1.0}[normalized]


def extract_channel(path, header, channel_index):
    channel = header["channels"][channel_index]
    native_hz = channel["samples"] / header["rec_seconds"]
    if not np.isclose(native_hz, 100.0, atol=1e-9, rtol=0):
        raise ValueError(f"Expected native 100 Hz EEG/EOG, found {native_hz} Hz")
    if channel["dmax"] == channel["dmin"]:
        raise ValueError("EDF digital calibration range is zero")
    offset = sum(c["samples"] for c in header["channels"][:channel_index])
    mm = np.memmap(path, dtype="<i2", mode="r", offset=header["header_bytes"],
                   shape=(header["n_records"], header["samples_per_rec"]))
    digital = np.asarray(mm[:, offset: offset + channel["samples"]], dtype=np.float64).reshape(-1)
    slope = (channel["pmax"] - channel["pmin"]) / (channel["dmax"] - channel["dmin"])
    physical = (digital - channel["dmin"]) * slope + channel["pmin"]
    del digital, mm
    return physical * volts_multiplier(channel["unit"]), native_hz


def independent_features(signals, epoch_indices, sample_rate=100, batch=96):
    idx = np.asarray(epoch_indices, dtype=np.int64)
    size = int(30 * sample_rate)
    offsets = np.arange(size, dtype=np.int64)
    freq = np.fft.rfftfreq(size, 1.0 / sample_rate)
    masks = ((freq >= 0.5) & (freq <= 4),
             (freq > 4) & (freq <= 8),
             (freq > 8) & (freq <= 13),
             (freq > 13) & (freq <= 30))
    result = np.empty((len(idx), 22), dtype=np.float64)
    for channel_no, signal in enumerate(signals):
        if (idx.max(initial=-1) + 1) * size > len(signal):
            raise ValueError("Verified epoch extends past the EDF signal")
        for start in range(0, len(idx), batch):
            end = min(start + batch, len(idx))
            x = signal[idx[start:end, None] * size + offsets]
            mean = np.mean(x, axis=1)
            variance = np.mean(np.square(x - mean[:, None]), axis=1)
            standard_deviation = np.sqrt(variance)
            spectrum = np.fft.rfft(x, axis=1)
            energy = np.square(spectrum.real) + np.square(spectrum.imag)
            power = np.column_stack([energy[:, mask].sum(axis=1) for mask in masks])
            power_sum = power.sum(axis=1, keepdims=True)
            ratios = np.divide(power, power_sum, out=np.zeros_like(power), where=power_sum > 0)
            result[start:end, channel_no * 11: (channel_no + 1) * 11] = np.column_stack(
                [mean, standard_deviation, variance, power, ratios])
    return result


def feature_comparison(reference, observed, feature_names, epoch_indices, recording):
    if observed.shape != reference.shape or reference.shape[1] != 22:
        raise ValueError("Saved and independently extracted feature shapes differ")
    diff = np.abs(reference - observed)
    allowed = ABS_TOL[None, :] + REL_TOL * np.abs(reference)
    ok = np.isfinite(observed) & np.isfinite(reference) & (diff <= allowed)
    feature_rows = []
    for column, name in enumerate(feature_names):
        selected = diff[:, column]
        allowed_col = allowed[:, column]
        feature_rows.append(dict(recording=recording, feature=name,
                                 n_epochs=len(epoch_indices), n_failed_values=int((~ok[:, column]).sum()),
                                 maximum_absolute_difference=float(selected.max()),
                                 median_absolute_difference=float(np.median(selected)),
                                 maximum_tolerance_ratio=float((selected / allowed_col).max()),
                                 tolerance_absolute=float(ABS_TOL[column]),
                                 tolerance_relative=float(REL_TOL)))
    failures = np.argwhere(~ok)
    examples = [dict(recording=recording, epoch_index=int(epoch_indices[r]),
                     feature=str(feature_names[c]), expected=float(reference[r, c]),
                     observed=float(observed[r, c]), absolute_difference=float(diff[r, c]),
                     allowed_difference=float(allowed[r, c]))
                for r, c in failures[:15]]
    return feature_rows, examples, int(len(failures)), int((~ok).any(axis=1).sum()), float((diff / allowed).max())


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def session_with_retries():
    s = requests.Session()
    s.headers["User-Agent"] = "SleepStaging-Independent-Feature-Audit/1.0 (research)"
    retry = Retry(total=3, connect=3, read=3, backoff_factor=1.5,
                  status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def source_sha256(session):
    try:
        r = session.get(BASE_URL + "SHA256SUMS.txt", timeout=60)
        r.raise_for_status()
        known = {}
        for line in r.text.splitlines():
            match = re.match(r"^([a-fA-F0-9]{64})\s+\*?(.+)$", line.strip())
            if match:
                known[match.group(2).removeprefix("./")] = match.group(1).lower()
        return known
    except requests.RequestException:
        return {}


def download_edf(session, recording, dest):
    protocol = "sleep-cassette" if recording.startswith("SC") else "sleep-telemetry"
    relative = f"{protocol}/{recording}-PSG.edf"
    url = BASE_URL + relative
    tmp = Path(str(dest) + ".part")
    digest = hashlib.sha256()
    total = 0
    with session.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with open(tmp, "wb") as output:
            for piece in response.iter_content(1024 * 1024):
                if piece:
                    output.write(piece)
                    digest.update(piece)
                    total += len(piece)
    if total < 256:
        raise ValueError("Downloaded EDF is too short")
    tmp.replace(dest)
    return relative, digest.hexdigest(), total


def load_inputs(feature_file, verified_file):
    with np.load(feature_file, allow_pickle=False) as f:
        X = f["X"].copy()
        labels = f["y"].astype(str)
        recording_ids = f["recordings"].astype(str)
        people = f["participants"].astype(str)
        names = f["feature_names"].astype(str)
    with zipfile.ZipFile(verified_file, "r") as z:
        with np.load(io.BytesIO(z.read("verified_epoch_indices.npz")), allow_pickle=False) as f:
            epoch_indices = f["epoch_index"].astype(np.int64)
            verified_rec = f["recordings"].astype(str)
            verified_person = f["participants"].astype(str)
    if not (np.array_equal(recording_ids, verified_rec) and np.array_equal(people, verified_person)):
        raise ValueError("Verified epoch indices do not align with saved features")
    indices = [i for i, n in enumerate(names) if n.startswith(("EEG_", "EOG_"))]
    selected_names = names[indices]
    if (X.shape[1] != 33 or len(indices) != 22 or
            [n.split("_", 2)[2] for n in selected_names] != list(FEATURE_KINDS) * 2):
        raise ValueError("Unexpected original feature schema")
    if len(X) != len(recording_ids) or len(X) != len(epoch_indices) or len(X) != len(labels):
        raise ValueError("Input shape mismatch")
    if len(np.unique(people)) != 50 or len(np.unique(recording_ids)) != 51 or len(X) != 110859:
        raise ValueError("Unexpected study cohort; expected 50 participants, 51 recordings, 110859 epochs")
    return X[:, indices], recording_ids, epoch_indices, selected_names


def audit(feature_file, verified_file, output_dir, first=0, last=None, stop_on_mismatch=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X, recording_ids, epoch_indices, names = load_inputs(feature_file, verified_file)
    recording_list = sorted(np.unique(recording_ids))
    last = len(recording_list) if last is None else min(int(last), len(recording_list))
    selected = recording_list[int(first):last]
    session = session_with_retries()
    expected_hashes = source_sha256(session)
    records, feat_rows, mismatch_examples = [], [], []
    source_file = output_dir / "_downloaded_psg.edf"
    try:
        for number, recording in enumerate(selected, 1):
            row = dict(recording=str(recording), protocol=str(recording)[:2])
            try:
                subset = np.flatnonzero(recording_ids == recording)
                epoch_ids = epoch_indices[subset]
                if not np.all(np.diff(epoch_ids) > 0):
                    raise ValueError("Epoch indices are not strictly increasing")
                relative, actual_hash, bytes_downloaded = download_edf(session, recording, source_file)
                reference_hash = expected_hashes.get(relative)
                if reference_hash is not None and reference_hash != actual_hash:
                    raise ValueError("Downloaded EDF SHA-256 disagrees with PhysioNet checksum")
                header = edf_header(source_file)
                eeg_id = next((i for i, ch in enumerate(header["channels"]) if "EEG" in ch["label"].upper()), None)
                eog_id = next((i for i, ch in enumerate(header["channels"]) if "EOG" in ch["label"].upper()), None)
                if eeg_id is None or eog_id is None:
                    raise ValueError("No EEG or EOG signal exists in EDF header")
                eeg, eeg_rate = extract_channel(source_file, header, eeg_id)
                eog, eog_rate = extract_channel(source_file, header, eog_id)
                values = independent_features((eeg, eog), epoch_ids, sample_rate=100)
                del eeg, eog
                per_feature, examples, n_fail, epochs_fail, worst_ratio = feature_comparison(
                    X[subset], values, names, epoch_ids, recording)
                feat_rows.extend(per_feature)
                mismatch_examples.extend(examples)
                row.update(dict(status="PASS" if n_fail == 0 else "MISMATCH",
                                epochs_compared=len(epoch_ids), values_compared=int(values.size),
                                mismatched_values=n_fail, mismatched_epochs=epochs_fail,
                                worst_tolerance_ratio=worst_ratio,
                                eeg_channel=header["channels"][eeg_id]["label"],
                                eog_channel=header["channels"][eog_id]["label"],
                                eeg_native_hz=eeg_rate, eog_native_hz=eog_rate,
                                eeg_physical_unit=header["channels"][eeg_id]["unit"],
                                eog_physical_unit=header["channels"][eog_id]["unit"],
                                edf_bytes=bytes_downloaded, edf_sha256=actual_hash,
                                source_checksum_verified=(reference_hash is not None)))
            except Exception as exc:
                row.update(dict(status="ERROR", message=f"{type(exc).__name__}: {exc}"))
            finally:
                source_file.unlink(missing_ok=True)
                Path(str(source_file) + ".part").unlink(missing_ok=True)
            records.append(row)
            print(f"{number}/{len(selected)} {recording}: {row['status']}",
                  f"({row.get('epochs_compared', 0)} epochs; {row.get('mismatched_values', 0)} mismatches)", flush=True)
            pd.DataFrame(records).to_csv(output_dir / "recording_audit.csv", index=False)
            pd.DataFrame(feat_rows).to_csv(output_dir / "per_feature_audit.csv", index=False)
            pd.DataFrame(mismatch_examples).to_csv(output_dir / "mismatch_examples.csv", index=False)
            if stop_on_mismatch and row["status"] != "PASS":
                print("Audit stopped at the first nonpassing record so the discrepancy can be investigated.")
                break
    finally:
        source_file.unlink(missing_ok=True)
    statuses = pd.Series([row["status"] for row in records], dtype="object").value_counts().to_dict()
    summary = dict(dataset="Sleep-EDF Expanded v1.0.0",
                   cohort="50 development participants and 51 PSG recordings",
                   method="Independent direct EDF digital sample decoding plus NumPy real FFT",
                   epochs_in_saved_dataset=len(recording_ids),
                   recordings_selected=len(selected), recordings_completed=len(records),
                   full_51_recording_audit=bool(first == 0 and last == 51 and len(records) == 51),
                   statuses={str(k): int(v) for k, v in statuses.items()},
                   fully_passed=bool(len(records) == len(selected) and all(r["status"] == "PASS" for r in records)),
                   numerical_relative_tolerance=REL_TOL,
                   absolute_tolerance_by_feature=dict(zip(names.tolist(), ABS_TOL.tolist())),
                   checksums_source_available=bool(expected_hashes),
                   saved_dataset_sha256=sha256_file(feature_file),
                   verified_timing_zip_sha256=sha256_file(verified_file),
                   limitations=["Uses previously verified epoch positions rather than independently reconstructing scored labels",
                                "A passing audit checks mathematical consistency with saved features, not physiological validity of the chosen spectral bands",
                                "The 20 independent holdout participants are not included in this saved development feature file"])
    (output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Recalculate development EEG/EOG features from the original EDF recordings")
    parser.add_argument("--features", required=True, help="Path to the original 50-person NPZ file")
    parser.add_argument("--verified", required=True, help="ZIP containing verified_epoch_indices.npz")
    parser.add_argument("--output", default="independent_feature_audit")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=51)
    parser.add_argument("--stop-on-mismatch", action="store_true")
    args = parser.parse_args()
    report = audit(args.features, args.verified, args.output, args.start, args.end, args.stop_on_mismatch)
    print(json.dumps(report, indent=2))
