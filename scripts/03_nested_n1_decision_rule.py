import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

CLASSES = np.array(["W", "N1", "N2", "N3", "REM"])
MULTIPLIERS = np.array([1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0])


def forest(trees, seed):
    return RandomForestClassifier(
        n_estimators=trees,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def ordered_probabilities(model, x):
    p = model.predict_proba(x)
    if set(model.classes_) != set(CLASSES):
        raise RuntimeError(f"Expected five stages, got {model.classes_}")
    return p[:, [list(model.classes_).index(c) for c in CLASSES]]


def from_probabilities(p, multiplier):

    scores = p.copy()
    scores[:, 1] *= multiplier
    return CLASSES[np.argmax(scores, axis=1)]


def one_metric(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    n1_truth = (y == "N1")
    n1_pred = (pred == "N1")
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=CLASSES, average="weighted", zero_division=0)),
        "n1_recall": float(np.sum(n1_truth & n1_pred) / np.sum(n1_truth)) if np.any(n1_truth) else np.nan,
        "n1_precision": float(np.sum(n1_truth & n1_pred) / np.sum(n1_pred)) if np.any(n1_pred) else 0.0,
    }


def per_person_scores(y, pred, group):
    rows = []
    for person in np.unique(group):
        mask = (group == person)
        rows.append({"participant": person, "n_epochs": int(mask.sum()), **one_metric(y[mask], pred[mask])})
    return pd.DataFrame(rows)


def select_multiplier(y, p, group, limit_accuracy_loss=0.01):
    """Choose multiplier from INNER out-of-fold predictions only.

    Optimize mean participant macro F1, subject to a <=1 percentage point
    drop in mean participant accuracy on inner held-out participants.
    Uses a small score margin to prefer the unmodified classifier on ties.
    """
    selection = []
    for mult in MULTIPLIERS:
        preds = from_probabilities(p, mult)
        df = per_person_scores(y, preds, group)
        selection.append({
            "multiplier": float(mult),
            "mean_participant_macro_f1": float(df.macro_f1.mean()),
            "mean_participant_accuracy": float(df.accuracy.mean()),
            "pooled_n1_recall": one_metric(y, preds)["n1_recall"],
            "pooled_n1_precision": one_metric(y, preds)["n1_precision"],
        })
    tab = pd.DataFrame(selection)
    original = tab.iloc[0]
    candidates = tab[tab.mean_participant_accuracy >= original.mean_participant_accuracy - limit_accuracy_loss]

    best = candidates.sort_values(["mean_participant_macro_f1", "multiplier"], ascending=[False, True]).iloc[0]
    chosen = float(best.multiplier) if best.mean_participant_macro_f1 > original.mean_participant_macro_f1 + 0.001 else 1.0
    return chosen, tab


def run(input_path, output_dir, trees=300, outer_folds=5, inner_folds=3, features="all33"):
    start = time.time()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(input_path, allow_pickle=False)
    expected = {"X", "y", "recordings", "participants", "feature_names"}
    if not expected.issubset(z.files):
        raise ValueError(f"Missing input keys: {sorted(expected - set(z.files))}")
    x = z["X"].astype(np.float32)
    y = z["y"].astype(str)
    groups = z["participants"].astype(str)
    recordings = z["recordings"].astype(str)
    names = z["feature_names"].astype(str)
    if not np.isfinite(x).all():
        raise ValueError("Missing/inf features: must audit before fitting")
    if set(np.unique(y)) != set(CLASSES):
        raise ValueError(f"Unexpected sleep stages: {np.unique(y)}")
    if len(np.unique(groups)) < outer_folds + 1:
        raise ValueError("Not enough distinct people for grouped CV")
    if features == "eeg_eog22":
        idx = np.array([i for i, n in enumerate(names) if n.startswith(("EEG", "EOG"))], dtype=int)
        if len(idx) != 22: raise ValueError(f"Expected 22 EEG/EOG features, found {len(idx)}")
        x = x[:, idx]
        names = names[idx]
    elif features != "all33":
        raise ValueError("features must be all33 or eeg_eog22")
    if x.shape[1] not in (33, 22):
        raise ValueError("Unexpected feature matrix width")

    print(f"Data: {len(np.unique(groups))} unique people; {len(np.unique(recordings))} recordings; {len(y)} epochs; {x.shape[1]} features", flush=True)
    print("This is EXPLORATORY. No subject may appear in its own held-out training set.", flush=True)
    outer = list(GroupKFold(n_splits=outer_folds).split(x, y, groups))
    predicted_baseline = np.empty(len(y), dtype="<U3")
    predicted_sensitive = np.empty(len(y), dtype="<U3")
    outer_folds_arr = np.zeros(len(y), dtype=np.int8)
    fold_rows = []
    selections = []

    for fold_i, (outer_tr, outer_te) in enumerate(outer, 1):
        train_groups = groups[outer_tr]
        if set(train_groups) & set(groups[outer_te]):
            raise AssertionError("Participant leakage in outer CV")
        x_train, y_train = x[outer_tr], y[outer_tr]
        inner_prob = np.full((len(outer_tr), len(CLASSES)), np.nan, dtype=np.float32)
        inner_partitions = list(GroupKFold(n_splits=inner_folds).split(x_train, y_train, train_groups))
        for inner_i, (inner_tr, inner_va) in enumerate(inner_partitions, 1):
            if set(train_groups[inner_tr]) & set(train_groups[inner_va]):
                raise AssertionError("Participant leakage in inner CV")
            clf = forest(trees, seed=42)
            clf.fit(x_train[inner_tr], y_train[inner_tr])
            inner_prob[inner_va] = ordered_probabilities(clf, x_train[inner_va])
            print(f"Outer {fold_i}/{outer_folds}, inner {inner_i}/{inner_folds} done", flush=True)
            del clf
        if not np.isfinite(inner_prob).all():
            raise AssertionError("Some inner-held-out predictions are missing")
        selected, tuning = select_multiplier(y_train, inner_prob, train_groups)
        tuning.insert(0, "outer_fold", fold_i)
        tuning.to_csv(output_dir / f"inner_thresholds_fold_{fold_i}.csv", index=False)
        selections.append({"outer_fold": fold_i, "n_training_people": len(np.unique(train_groups)), "n_heldout_people": len(np.unique(groups[outer_te])), "chosen_n1_multiplier": selected})

        final_clf = forest(trees, seed=42)
        final_clf.fit(x_train, y_train)
        probabilities = ordered_probabilities(final_clf, x[outer_te])
        raw = from_probabilities(probabilities, 1.0)
        tuned = from_probabilities(probabilities, selected)
        predicted_baseline[outer_te] = raw
        predicted_sensitive[outer_te] = tuned
        outer_folds_arr[outer_te] = fold_i
        for method, pred in [("baseline", raw), ("n1_sensitive", tuned)]:
            fold_rows.append({"outer_fold": fold_i, "method": method, "chosen_n1_multiplier": selected, "n_heldout_epochs": len(outer_te), **one_metric(y[outer_te], pred)})
        print(f"OUTER {fold_i}/{outer_folds}: multiplier={selected:.2f}, N1 recall {one_metric(y[outer_te], raw)['n1_recall']:.3f} -> {one_metric(y[outer_te], tuned)['n1_recall']:.3f}; elapsed {int(time.time() - start)}s", flush=True)
        del final_clf

    if (outer_folds_arr == 0).any():
        raise AssertionError("Some epochs did not receive an outer held-out prediction")
    pred_df = pd.DataFrame({
        "recording": recordings,
        "participant": groups,
        "protocol": np.where(np.char.startswith(groups, "SC"), "SC", "ST"),
        "outer_fold": outer_folds_arr,
        "true_stage": y,
        "baseline_pred": predicted_baseline,
        "n1_sensitive_pred": predicted_sensitive,
    })
    pred_df.to_csv(output_dir / "heldout_predictions.csv.gz", index=False, compression="gzip")
    pd.DataFrame(fold_rows).to_csv(output_dir / "outer_fold_metrics.csv", index=False)
    pd.DataFrame(selections).to_csv(output_dir / "fold_threshold_choices.csv", index=False)

    summary = []
    people_rows = []
    for method, prediction in [("baseline", predicted_baseline), ("n1_sensitive", predicted_sensitive)]:
        for protocol in ["ALL", "SC", "ST"]:
            mask = np.ones(len(y), dtype=bool) if protocol == "ALL" else np.char.startswith(groups, protocol)
            summary.append({"method": method, "protocol": protocol, "people": int(len(np.unique(groups[mask]))), "epochs": int(mask.sum()), **one_metric(y[mask], prediction[mask])})
        per = per_person_scores(y, prediction, groups)
        per.insert(1, "protocol", per.participant.str[:2])
        per.insert(0, "method", method)
        people_rows.append(per)
        pd.DataFrame(confusion_matrix(y, prediction, labels=CLASSES), index=CLASSES, columns=CLASSES).to_csv(output_dir / f"confusion_{method}.csv")

    summary = pd.DataFrame(summary)
    summary.to_csv(output_dir / "pooled_summary.csv", index=False)
    people = pd.concat(people_rows, ignore_index=True)
    people.to_csv(output_dir / "participant_metrics.csv", index=False)


    rng = np.random.default_rng(20261107)
    bootstrap = []
    a = people[people.method == "baseline"].set_index("participant").sort_index()
    b = people[people.method == "n1_sensitive"].set_index("participant").sort_index()
    assert list(a.index) == list(b.index)
    for metric in ["accuracy", "macro_f1", "n1_recall", "n1_precision"]:
        for protocol in ["ALL", "SC", "ST"]:
            select = np.ones(len(a), dtype=bool) if protocol == "ALL" else (a.protocol.to_numpy() == protocol)
            deltas = (b.loc[:, metric].to_numpy() - a.loc[:, metric].to_numpy())[select]
            deltas = deltas[np.isfinite(deltas)]
            if not len(deltas): continue
            means = rng.choice(deltas, size=(10000, len(deltas)), replace=True).mean(axis=1)
            bootstrap.append({"metric": metric, "protocol": protocol, "n_participants": len(deltas),
                              "mean_participant_difference": float(deltas.mean()),
                              "bootstrap_ci_2_5": float(np.quantile(means, 0.025)),
                              "bootstrap_ci_97_5": float(np.quantile(means, 0.975))})
    pd.DataFrame(bootstrap).to_csv(output_dir / "paired_participant_bootstrap.csv", index=False)


    md = f"""# Exploratory participant-nested N1 decision experiment

Input data: {len(np.unique(groups))} unique participants, {len(np.unique(recordings))} recordings,
{len(y)} retained epochs, {x.shape[1]} features ({features}).

Nested evaluation: {outer_folds}-fold outer GroupKFold by participant, {inner_folds}-fold
inner GroupKFold using only outer training participants. The N1 multiplier was chosen
inside each training partition by mean participant macro-F1, allowing at most 1
percentage point loss in mean participant accuracy. Standard five-class labels
are always preserved: W, N1, N2, N3, REM. No merging.

Models: RandomForestClassifier with the study's previous hyperparameters (n_estimators={trees},
max_depth=20, min_samples_split=5, min_samples_leaf=2, class_weight='balanced', seed=42).

CAUTIONS: This is exploratory because feature choices and previous model hyperparameters
were motivated by earlier work on the same 50-person corpus. The N1 multiplier changes
the decision rule, not the training model or probability calibration. No raw EDF timestamps,
Lights Off/On, clinical sleep metrics, or independent external cohort were evaluated.
The participant-bootstrap CI describes paired differences in this corpus, not a new cohort.
A result without improvement is informative; do not relabel outcomes or choose a threshold
using the outer-fold held-out predictions.
"""
    (output_dir / "README.md").write_text(md, encoding="utf8")
    (output_dir / "run_config.json").write_text(json.dumps({
        "experiment": "nested_n1_sensitivity", "input": str(input_path), "outer_folds": outer_folds,
        "inner_folds": inner_folds, "trees": trees, "features": features,
        "candidate_n1_multipliers": MULTIPLIERS.tolist(),
        "participant_count": int(len(np.unique(groups))), "recording_count": int(len(np.unique(recordings))),
        "epoch_count": int(len(y)), "elapsed_seconds": round(time.time()-start,1)}, indent=2))


    delta = b.loc[:, ["n1_recall", "macro_f1"]] - a.loc[:, ["n1_recall", "macro_f1"]]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(delta.n1_recall, delta.macro_f1, alpha=0.72)
    ax.axhline(0, linewidth=0.9, linestyle="--")
    ax.axvline(0, linewidth=0.9, linestyle="--")
    ax.set_xlabel("Participant N1 recall change")
    ax.set_ylabel("Participant macro-F1 change")
    ax.set_title("N1-sensitive decision rule: held-out participants")
    fig.tight_layout()
    fig.savefig(output_dir / "n1_tradeoff_by_participant.png", dpi=170)
    plt.close(fig)

    print("\nPOOLED SUMMARY\n", summary.to_string(index=False), flush=True)
    print("\nCHOSEN MULTIPLIERS\n", pd.DataFrame(selections).to_string(index=False), flush=True)
    print("\nOutput folder:", output_dir, "\nTotal elapsed seconds:", round(time.time()-start,1), flush=True)
    return summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="n1_rescue_results")
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--features", choices=["all33", "eeg_eog22"], default="all33")
    args = parser.parse_args()
    run(args.input, args.output, trees=args.trees,
        outer_folds=args.outer_folds, inner_folds=args.inner_folds, features=args.features)
