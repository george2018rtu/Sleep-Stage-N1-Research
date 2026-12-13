"""V19 exploratory extension of 11_shuffled_temporal_control.ipynb.
Run in directory containing original three inputs. Only shuffled RFs are fitted.
"""
import argparse
import hashlib
import io
import json
import platform
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, cohen_kappa_score

STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
SEEDS = list(range(42, 52))
MODEL = dict(n_estimators=300, max_depth=20, min_samples_split=5,
             min_samples_leaf=2, class_weight='balanced', random_state=42, n_jobs=-1)
FILES = ['sleep_staging_combined_50people.npz', 'n1_verified_temporal_results.zip', 'n1_eeg_eog_robustness_results.zip']

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def scores(truth, prediction):
    p, r, f, _ = precision_recall_fscore_support(truth, prediction, labels=['N1'], zero_division=0)
    return dict(accuracy=float(accuracy_score(truth, prediction)),
                macro_f1=float(f1_score(truth, prediction, labels=STAGES, average='macro', zero_division=0)),
                n1_precision=float(p[0]), n1_recall=float(r[0]), n1_f1=float(f[0]),
                kappa=float(cohen_kappa_score(truth, prediction, labels=STAGES)))

def make_shuffled_features(seed, min_distance=10):
    # Original notebook algorithm: retain RNG draw order, including missing slots.
    rng = np.random.default_rng(seed)
    random_blocks = []
    own_rows = np.arange(len(y))
    for gap, valid in zip((1, 2), valid_flags):
        source = own_rows.copy()
        for rec, rows in recording_rows.items():
            if len(rows) <= 2 * min_distance + 3:
                raise ValueError(f'Recording too short for a nonlocal control: {rec}')
            chosen = rng.choice(rows, size=len(rows), replace=True)
            too_close = np.abs(epoch_index[chosen] - epoch_index[rows]) <= min_distance
            tries = 0
            while np.any(too_close) and tries < 200:
                chosen[too_close] = rng.choice(rows, size=int(too_close.sum()), replace=True)
                too_close = np.abs(epoch_index[chosen] - epoch_index[rows]) <= min_distance
                tries += 1
            if np.any(too_close):
                raise RuntimeError(f'Unable to sample nonlocal epochs for recording {rec}')
            source[rows] = chosen
        source[~valid] = own_rows[~valid]
        assert np.array_equal(recordings[source], recordings)
        assert np.all(np.abs(epoch_index[source[valid]] - epoch_index[valid]) > min_distance)
        random_blocks.append(X22[source])
    flags = [valid.astype(np.float32)[:, None] for valid in valid_flags]
    result = np.hstack([X22, *random_blocks, *flags]).astype(np.float32)
    assert result.shape == (len(y), 68)
    return result

def atomic_npz(path, **arrays):
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)

def main():
    global y, recordings, participants, epoch_index, X22, valid_flags, recording_rows
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true', help='Run all prespecified seeds after seed-42 reproduction gate')
    ap.add_argument('--root', type=Path, default=Path.cwd())
    args = ap.parse_args()
    root = args.root.resolve()
    paths = [root / name for name in FILES]
    for p in paths:
        if not p.is_file(): raise FileNotFoundError(p)
    out = root / 'v19_shuffled_control_results'
    out.mkdir(exist_ok=True)
    with np.load(paths[0], allow_pickle=False) as d:
        X, y, recordings, participants, feature_names = (d[k] for k in ('X','y','recordings','participants','feature_names'))
    with zipfile.ZipFile(paths[1]) as z:
        with np.load(io.BytesIO(z.read('verified_epoch_indices.npz')), allow_pickle=False) as d:
            epoch_index = d['epoch_index']
            assert np.array_equal(recordings, d['recordings'])
            assert np.array_equal(participants, d['participants'])
    with zipfile.ZipFile(paths[2]) as z:
        pred_file = next(n for n in z.namelist() if n.endswith('out_of_fold_predictions.npz'))
        with np.load(io.BytesIO(z.read(pred_file)), allow_pickle=False) as d:
            for key, arr in [('y',y), ('recordings',recordings), ('participants',participants), ('epoch_index',epoch_index)]:
                assert np.array_equal(arr, d[key]), f'Archived {key} order differs'
            pred_current, pred_real = d['EEG_EOG_current'], d['EEG_EOG_previous_two']
    keep = [i for i, name in enumerate(feature_names) if str(name).startswith(('EEG_', 'EOG_'))]
    assert X.shape == (110859,33) and len(y) == 110859 and len(keep) == 22
    assert len(np.unique(participants)) == 50 and len(np.unique(recordings)) == 51
    assert np.isfinite(X).all() and set(np.unique(y)) == set(STAGES)
    X22 = X[:, keep].astype(np.float32)
    lookup = {(str(rec), int(ep)): pos for pos, (rec, ep) in enumerate(zip(recordings, epoch_index))}
    assert len(lookup) == len(y)
    valid_flags = [np.fromiter((lookup.get((str(rec), int(ep)-gap), -1) >= 0 for rec, ep in zip(recordings, epoch_index)), dtype=bool, count=len(y)) for gap in (1,2)]
    recording_rows = {rec: np.flatnonzero(recordings == rec) for rec in np.unique(recordings)}
    folds = list(GroupKFold(n_splits=5).split(X22, y, groups=participants))
    fold_ids = np.zeros(len(y), dtype=np.int8)
    for k, (tr, te) in enumerate(folds, 1):
        assert not set(participants[tr]) & set(participants[te])
        assert not np.any(fold_ids[te])
        fold_ids[te] = k
    assert np.all(fold_ids > 0)
    receipt = dict(inputs={p.name: sha(p) for p in paths}, script_sha256=sha(Path(__file__)),
                   python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                   model=MODEL, seeds=SEEDS, min_distance_epochs=10, fold_sha256=hashlib.sha256(fold_ids.tobytes()).hexdigest(),
                   status='exploratory; development cohort only')
    receipt_path = out / 'run_receipt.json'
    if receipt_path.exists():
        if json.loads(receipt_path.read_text(encoding='utf-8')) != receipt:
            raise RuntimeError('Input, script, environment or fold receipt changed. Do not mix results. Preserve this output directory and start a new run.')
    else:
        receipt_path.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    pd.DataFrame({'participant':participants,'fold':fold_ids}).drop_duplicates().to_csv(out/'participant_folds.csv',index=False)
    current, real = scores(y,pred_current), scores(y,pred_real)
    print('Archived current:', current, flush=True)
    print('Archived aligned:', real, flush=True)
    assert round(current['n1_f1'],4) == 0.3427 and round(real['n1_f1'],4) == 0.3943
    prediction_map = {'current':pred_current,'real_predecessors':pred_real}
    fold_rows = []
    for seed in (SEEDS if args.all else [42]):
        print(f'\nShuffle seed {seed}', flush=True)
        Xshuf = make_shuffled_features(seed)
        preds = np.full(len(y),'',dtype='U3')
        for k,(tr,te) in enumerate(folds,1):
            cp = out / f'seed_{seed}_fold_{k}.npz'
            if cp.exists():
                with np.load(cp,allow_pickle=False) as d:
                    assert np.array_equal(te,d['indices'])
                    pred = d['prediction']
                print(f'  Fold {k}/5 loaded checkpoint',flush=True)
            else:
                clf = RandomForestClassifier(**MODEL)
                clf.fit(Xshuf[tr],y[tr])
                pred = clf.predict(Xshuf[te])
                atomic_npz(cp,indices=te,prediction=pred)
                del clf
            assert len(pred) == len(te) and set(np.unique(pred)).issubset(STAGES)
            preds[te] = pred
            sc = scores(y[te],pred)
            fold_rows.append(dict(seed=seed,fold=k,n_epochs=len(te),**sc))
            print(f'  Fold {k}/5: macro-F1={sc["macro_f1"]:.4f}; N1 F1={sc["n1_f1"]:.4f}',flush=True)
        assert np.all(preds!='')
        prediction_map[f'shuffled_{seed}'] = preds.copy()
        summary = pd.DataFrame([dict(method=m,n_epochs=len(y),**scores(y,p)) for m,p in prediction_map.items()])
        summary.to_csv(out/'summary.csv',index=False)
        pd.DataFrame(fold_rows).to_csv(out/'fold_metrics.csv',index=False)
        atomic_npz(out/'out_of_fold_predictions.npz',y=y,recordings=recordings,participants=participants,epoch_index=epoch_index,**prediction_map)
        print(summary.tail(1).to_string(index=False),flush=True)
        if seed == 42:
            sc = scores(y,preds)
            if not (round(sc['accuracy']*100,2)==84.53 and round(sc['macro_f1'],4)==0.6964 and round(sc['n1_f1'],4)==0.3284):
                raise RuntimeError('Seed 42 does not match published rounded metrics; inspect environment and provenance before continuing. Outputs retained.')
            print('Seed 42 rounded-metric reproduction: PASS',flush=True)
    people = pd.DataFrame([dict(method=m,participant=str(person),n_epochs=int(mask.sum()),**scores(y[mask],p[mask]))
        for m,p in prediction_map.items() for person in np.unique(participants) for mask in [participants==person]])
    people.to_csv(out/'participant_metrics.csv',index=False)
    rng = np.random.default_rng(20261116)
    real_people = people[people.method=='real_predecessors'].set_index('participant')
    boot = []
    for method in [m for m in prediction_map if m.startswith('shuffled_')]:
        control = people[people.method==method].set_index('participant').loc[real_people.index]
        for metric in ['n1_f1','macro_f1','accuracy','kappa']:
            diff = (real_people[metric]-control[metric]).to_numpy()
            means = diff[rng.integers(0,len(diff),size=(10000,len(diff)))].mean(axis=1)
            boot.append(dict(comparison=f'real_minus_{method}',metric=metric,mean_paired_participant_diff=float(diff.mean()),
                ci95_low=float(np.quantile(means,.025)),ci95_high=float(np.quantile(means,.975)),
                participants_real_better=int((diff>0).sum()),participants_shuffled_better=int((diff<0).sum())))
    pd.DataFrame(boot).to_csv(out/'participant_bootstrap.csv',index=False)
    shuffled = summary[summary.method.str.startswith('shuffled_')]
    stats = []
    for metric in ['n1_f1','macro_f1','accuracy','n1_precision','n1_recall','kappa']:
        a = shuffled[metric]
        stats.append(dict(metric=metric,n_seeds=len(a),mean=float(a.mean()),sd_sample=float(a.std(ddof=1)) if len(a)>1 else None,
            minimum=float(a.min()),maximum=float(a.max()),aligned=float(real[metric]),aligned_minus_mean=float(real[metric]-a.mean()),aligned_better_seeds=int((real[metric]>a).sum())))
    pd.DataFrame(stats).to_csv(out/'seed_distribution.csv',index=False)
    print('\nPOOLED SUMMARY\n',summary.to_string(index=False),flush=True)
    print('\nSEED DISTRIBUTION\n',pd.DataFrame(stats).to_string(index=False),flush=True)
    print(f'\nCompleted {len(shuffled)}/10 seeds. Results: {out}',flush=True)

if __name__ == '__main__':
    main()
