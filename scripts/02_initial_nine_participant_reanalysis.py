from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


valid_rows = [r for r in results if r.get('status') == 'success']
assert len(valid_rows) == len(all_features) == len(all_labels), (
    'Successful-recording rows do not match your extracted feature/label lists.'
)

X = np.vstack(all_features)
y5 = np.concatenate(all_labels).astype(str)
recordings = np.concatenate([
    np.repeat(str(r['subject_id']), len(y))
    for r, y in zip(valid_rows, all_labels)
])


participants = np.array([record[:5] for record in recordings])
assert len(X) == len(y5) == len(recordings) == len(participants)
assert np.isfinite(X).all(), 'Non-finite features found; fix these before fitting.'

print('Recordings:', len(np.unique(recordings)))
print('Distinct people:', len(np.unique(participants)))
print('Epochs:', len(y5), 'Features:', X.shape[1])
print('Participant-to-recording lookup:')
print(pd.DataFrame({'recording': np.unique(recordings)}).assign(
    participant=lambda d: d['recording'].str[:5]
).to_string(index=False))

def merged_w(labels):
    labels = np.asarray(labels, dtype=str).copy()
    labels[labels == 'N1'] = 'W'
    return labels

def merged_n2(labels):
    labels = np.asarray(labels, dtype=str).copy()
    labels[labels == 'N1'] = 'N2'
    return labels

label_sets = {
    'Original_5': y5,
    'N1_as_W': merged_w(y5),
    'N1_as_N2': merged_n2(y5),
}


rf_params = dict(
    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
)

logo = LeaveOneGroupOut()
pred = {name: np.empty(y5.shape, dtype=object) for name in label_sets}
for fold, (tr, te) in enumerate(logo.split(X, y5, groups=participants), start=1):
    test_person = np.unique(participants[te])
    assert len(test_person) == 1
    assert not set(participants[tr]).intersection(set(participants[te]))
    print(f'Fold {fold}: held out {test_person[0]} ({len(te)} epochs)')
    for strategy, labels in label_sets.items():
        clf = RandomForestClassifier(**rf_params)
        clf.fit(X[tr], labels[tr])
        pred[strategy][te] = clf.predict(X[te])


y4w = merged_w(y5)
pred_5_projected = merged_w(pred['Original_5'])
pred_4w = np.asarray(pred['N1_as_W'], dtype=str)

rows = []
for method, truth, guessed, classes in [
    ('Original 5 classes', y5, pred['Original_5'], ['W', 'N1', 'N2', 'N3', 'REM']),
    ('5-class model mapped to 4 classes', y4w, pred_5_projected, ['W', 'N2', 'N3', 'REM']),
    ('N1-Wake model, 4 classes', y4w, pred_4w, ['W', 'N2', 'N3', 'REM']),
    ('N1-N2 model, 4 classes', merged_n2(y5), pred['N1_as_N2'], ['W', 'N2', 'N3', 'REM']),
]:
    rows.append({
        'method': method,
        'accuracy': accuracy_score(truth, guessed),
        'macro_f1': f1_score(truth, guessed, labels=classes, average='macro', zero_division=0),
        'weighted_f1': f1_score(truth, guessed, labels=classes, average='weighted', zero_division=0),
    })
summary = pd.DataFrame(rows)
print('\nHELD-OUT PARTICIPANT RESULTS (all out-of-fold predictions):')
print(summary.to_string(index=False, float_format=lambda z: f'{z:.4f}'))


per_person = []
for person in np.unique(participants):
    mask = participants == person
    p5 = np.asarray(pred['Original_5'][mask], dtype=str)
    p4 = np.asarray(pred['N1_as_W'][mask], dtype=str)
    t5 = y5[mask]
    t4 = y4w[mask]
    per_person.append({
        'participant': person,
        'n_epochs': int(mask.sum()),
        'five_class_accuracy': accuracy_score(t5, p5),
        'mapped_five_to_four_accuracy': accuracy_score(t4, merged_w(p5)),
        'n1_wake_four_accuracy': accuracy_score(t4, p4),
        'mapped_five_to_four_macro_f1': f1_score(
            t4, merged_w(p5), labels=['W','N2','N3','REM'], average='macro', zero_division=0),
        'n1_wake_four_macro_f1': f1_score(
            t4, p4, labels=['W','N2','N3','REM'], average='macro', zero_division=0),
    })
per_person = pd.DataFrame(per_person)
per_person['paired_accuracy_difference'] = (
    per_person['n1_wake_four_accuracy'] - per_person['mapped_five_to_four_accuracy']
)
print('\nPER-PARTICIPANT FAIR COMPARISON:')
print(per_person.to_string(index=False, float_format=lambda z: f'{z:.4f}'))
print('Mean participant-level difference:', round(per_person.paired_accuracy_difference.mean(), 4))


rng = np.random.default_rng(42)
differences = per_person['paired_accuracy_difference'].to_numpy()
boot_means = rng.choice(differences, size=(10000, len(differences)), replace=True).mean(axis=1)
print('Exploratory 95% participant-bootstrap CI for the mean accuracy difference:',
      np.quantile(boot_means, [0.025, 0.975]))


wrong_original = np.asarray(pred['Original_5'], dtype=str) != y5
n1_errors = int(np.sum(wrong_original & (y5 == 'N1')))
all_errors = int(np.sum(wrong_original))
n1_fraction_of_errors = n1_errors / all_errors if all_errors else np.nan
n1_recall = np.mean(np.asarray(pred['Original_5'], dtype=str)[y5 == 'N1'] == 'N1')
print('\nN1 ERROR AUDIT (held-out people, not old split):')
print('Total five-class errors:', all_errors)
print('Errors on true N1 epochs:', n1_errors)
print('Fraction of all errors from N1:', f'{n1_fraction_of_errors:.2%}')
print('N1 recall:', f'{n1_recall:.2%}')
print('Original 5-class confusion matrix:')
print(pd.DataFrame(
    confusion_matrix(y5, pred['Original_5'], labels=['W','N1','N2','N3','REM']),
    index=['W','N1','N2','N3','REM'],
    columns=['W','N1','N2','N3','REM']))


clinical_audit = []
for record in np.unique(recordings):
    mask = recordings == record
    truth = y5[mask]
    p5 = np.asarray(pred['Original_5'][mask], dtype=str)
    p4 = np.asarray(pred['N1_as_W'][mask], dtype=str)
    clinical_audit.append({
        'recording': record,
        'n_retained_epochs': int(mask.sum()),
        'original_N1_minutes': float(np.sum(truth == 'N1') * 0.5),
        'reference_sleep_minutes_scored_only': float(np.isin(truth, ['N1','N2','N3','REM']).sum() * 0.5),
        'five_class_pred_sleep_minutes_scored_only': float(np.isin(p5, ['N1','N2','N3','REM']).sum() * 0.5),
        'merged_wake_pred_sleep_minutes_scored_only': float(np.isin(p4, ['N2','N3','REM']).sum() * 0.5),
    })
clinical_audit = pd.DataFrame(clinical_audit)
clinical_audit['merged_wake_sleep_error_minutes'] = (
    clinical_audit['merged_wake_pred_sleep_minutes_scored_only'] -
    clinical_audit['reference_sleep_minutes_scored_only']
)
print('\nSLEEP-DURATION AUDIT, NOT A FULL CLINICAL METRIC VALIDATION:')
print(clinical_audit.to_string(index=False))
print('Mean absolute difference from reference (scored-epoch minutes):',
      clinical_audit['merged_wake_sleep_error_minutes'].abs().mean())


output_dir = Path(project_folder) / 'reanalysis_subject_held_out' if 'project_folder' in globals() else Path('.')
output_dir.mkdir(parents=True, exist_ok=True)
summary.to_csv(output_dir / 'held_out_summary.csv', index=False)
per_person.to_csv(output_dir / 'per_participant_comparison.csv', index=False)
clinical_audit.to_csv(output_dir / 'scored_epoch_sleep_audit.csv', index=False)
pd.DataFrame({
    'recording': recordings,
    'participant': participants,
    'true_original': y5,
    'pred_original_held_out': pred['Original_5'],
    'true_N1_as_W': y4w,
    'pred_N1_as_W_held_out': pred['N1_as_W'],
    'pred_N1_as_N2_held_out': pred['N1_as_N2'],
}).to_csv(output_dir / 'held_out_epoch_predictions.csv', index=False)
print('\nSaved audit CSV files to:', output_dir)
