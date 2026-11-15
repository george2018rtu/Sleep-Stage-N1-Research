#!/usr/bin/env python3
"""Check all pooled study metrics against saved out-of-fold predictions."""
from pathlib import Path
import io
import zipfile
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

STAGES=['W','N1','N2','N3','REM']
ROOT=Path(__file__).resolve().parents[1]
FILES=[
 ('n1_eeg_eog_robustness_results.zip','out_of_fold_predictions.npz',
  ('EEG_EOG_current','EEG_EOG_previous_two')),
 ('n1_lstm_grouped_results.zip','heldout_predictions.npz',
  ('RF_current','RF_previous_two','LSTM_current','LSTM_previous_two')),
 ('n1_independent_cohort_results.zip','independent_predictions.npz',
  ('RF_current','RF_previous_two')),
]

def scores(y,p):
    precision,recall,fscore,_=precision_recall_fscore_support(
        y,p,labels=['N1'],zero_division=0)
    return {'accuracy':float(accuracy_score(y,p)),
            'macro_f1':float(f1_score(y,p,labels=STAGES,average='macro',zero_division=0)),
            'n1_precision':float(precision[0]),
            'n1_recall':float(recall[0]),'n1_f1':float(fscore[0])}

def main():
    reports=[]
    for archive,pred_file,methods in FILES:
        with zipfile.ZipFile(ROOT/'results'/archive) as z:
            expected=pd.read_csv(io.BytesIO(z.read('summary.csv')))
            with np.load(io.BytesIO(z.read(pred_file)),allow_pickle=False) as p:
                y=p['y'].copy()
                rec=p['recordings'].copy()
                people=p['participants'].copy() if 'participants' in p else p['people'].copy()
                assert len(y)==len(rec)==len(people)
                assert set(np.unique(y))==set(STAGES)
                for meth in methods:
                    pred=p[meth]
                    for proto in ('ALL','SC','ST'):
                        mask=np.ones(len(y),dtype=bool) if proto=='ALL' else np.char.startswith(rec,proto)
                        target=expected[(expected['method']==meth)&(expected['protocol']==proto)]
                        assert len(target)==1,(archive,meth,proto)
                        actual=scores(y[mask],pred[mask])
                        assert int(target.iloc[0]['n_epochs'])==int(mask.sum())
                        for key,value in actual.items():
                            delta=abs(value-float(target.iloc[0][key]))
                            assert delta<1e-12,(archive,meth,proto,key,delta)
                        reports.append((archive,meth,proto,int(mask.sum())))
        print('PASS',archive)
    with zipfile.ZipFile(ROOT/'results'/'n1_independent_cohort_results.zip') as z:
        with np.load(io.BytesIO(z.read('independent_predictions.npz')),allow_pickle=False) as p:
            holdout=set(map(str,p['participants']))
    with np.load(ROOT/'data'/'sleep_staging_combined_50people.npz',allow_pickle=False) as dev:
        development=set(map(str,dev['participants']))
    assert not holdout & development,'Holdout/development overlap'
    assert len(holdout)==20 and len(development)==50
    print('PASS holdout/development participant independence')
    print('PASS',len(reports),'protocol/method summaries')

if __name__=='__main__':
    main()
