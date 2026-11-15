"""Post hoc prediction-only sensitivity to nearly flat EEG and EOG epochs."""

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def load_npz_zip(archive, member):
    with zipfile.ZipFile(archive) as f:
        with np.load(io.BytesIO(f.read(member)), allow_pickle=False) as data:
            return {k: data[k].copy() for k in data.files}


def metrics(y, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(y, predicted, labels=["N1"], zero_division=0)
    return dict(n=len(y), accuracy=accuracy_score(y, predicted),
                macro_f1=f1_score(y, predicted, labels=["W", "N1", "N2", "N3", "REM"], average="macro", zero_division=0),
                n1_precision=float(precision[0]), n1_recall=float(recall[0]), n1_f1=float(f1[0]))


def main(args):
    with np.load(args.features, allow_pickle=False) as data:
        X=data["X"]
        recording=data["recordings"].astype(str)
        names=data["feature_names"].astype(str)
    verified=load_npz_zip(args.verified, "verified_epoch_indices.npz")
    pred=load_npz_zip(args.predictions, "out_of_fold_predictions.npz")
    epoch=verified["epoch_index"]
    assert np.array_equal(recording, verified["recordings"])
    assert np.array_equal(recording, pred["recordings"])
    assert np.array_equal(epoch, pred["epoch_index"])
    index={name:i for i,name in enumerate(names)}
    powers=[]
    for kind in ("EEG_1", "EOG_2"):
        columns=[index[f"{kind}_{band}_abs"] for band in ("delta", "theta", "alpha", "beta")]
        powers.append(X[:,columns].sum(axis=1))
    low=(powers[0] < 1e-30) & (powers[1] < 1e-30)
    affected={(recording[i], int(epoch[i])+offset) for i in np.flatnonzero(low) for offset in range(3)}
    context=np.fromiter(((r,int(e)) in affected for r,e in zip(recording,epoch)),dtype=bool,count=len(epoch))
    rows=[]
    for name, mask in (("all", np.ones(len(low),dtype=bool)), ("exclude_38_direct",~low),
                       ("exclude_38_and_two_following",~context)):
        for method in ("EEG_EOG_current", "EEG_EOG_previous_two"):
            rows.append(dict(subset=name, method=method, **metrics(pred["y"][mask], pred[method][mask])))
    output=Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output/"prediction_only_sensitivity.csv",index=False)
    pd.DataFrame({"recording":recording[low],"epoch_index":epoch[low]}).to_csv(output/"low_power_epoch_indices.csv",index=False)
    print(f"{low.sum()} low-power epochs; {context.sum()} potentially affected prediction rows")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Assess the reported out-of-fold predictions after excluding very low-power features")
    parser.add_argument("--features",required=True)
    parser.add_argument("--verified",default="results/n1_verified_temporal_results.zip")
    parser.add_argument("--predictions",default="results/n1_peerj_final_reproduction.zip")
    parser.add_argument("--output",default="independent_audit_sensitivity")
    main(parser.parse_args())
