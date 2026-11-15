#!/usr/bin/env python3
"""N1-Wake label-merging robustness excluding all EMG features.
Fixed 5 GroupKFold splits, 300-tree RandomForest, common-label comparator.
"""
import json,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
b=Path('/mnt/data');o=b/'sleep_staging_n1_extension'; d=np.load(b/'sleep_staging_combined_50people.npz');
X=d['X'].astype('float32')[:,:22]; y=d['y'];g=d['participants']; rec=d['recordings'];y4=np.where(y=='N1','W',y)
old=pd.read_csv(o/'extended_out_of_fold_predictions.csv.gz',compression='gzip')
assert (old.true_stage.to_numpy()==y).all();assert (old.participant.to_numpy()==g).all()
pred22=old['pred_EEG+EOG_22'].to_numpy()
base=np.where(pred22=='N1','W',pred22)
out=np.empty(len(y),dtype='<U3')
for i,(tr,te) in enumerate(GroupKFold(n_splits=5).split(X,y,g),1):
 st=time.time();m=RandomForestClassifier(n_estimators=300,max_depth=20,min_samples_split=5,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=4)
 m.fit(X[tr],y4[tr]);out[te]=m.predict(X[te]);del m
 print('N1-Wake EEG+EOG robustness fold',i,'sec',round(time.time()-st,1),flush=True)
summary=[]
for name,p in [('Original 22-feature model remapped',base),('Retrained N1-Wake 22-feature',out)]:
 summary.append(dict(method=name,pooled_accuracy=float(accuracy_score(y4,p)),pooled_macro_f1=float(f1_score(y4,p,labels=['W','N2','N3','REM'],average='macro',zero_division=0))))
part=[]
for person in np.unique(g):
 mask=g==person
 part.append(dict(participant=person,protocol=person[:2],n_epochs=int(mask.sum()),remapped_original_accuracy=float(accuracy_score(y4[mask],base[mask])),retrained_n1wake_accuracy=float(accuracy_score(y4[mask],out[mask])),paired_difference=float(accuracy_score(y4[mask],out[mask])-accuracy_score(y4[mask],base[mask]))))
part=pd.DataFrame(part);part.to_csv(o/'n1wake_22feature_per_participant.csv',index=False)
vals=part.paired_difference.to_numpy();rng=np.random.default_rng(42);bs=rng.choice(vals,size=(10000,len(vals)),replace=True).mean(axis=1)
obj={'summary':summary,'mean_paired_participant_difference':float(vals.mean()),'bootstrap_95_ci':[float(z) for z in np.percentile(bs,[2.5,97.5])],'notes':'Exploratory robustness check selected after prior feature tests; not an independent validation sample.'}
(o/'n1wake_22feature_robustness.json').write_text(json.dumps(obj,indent=2));pd.DataFrame(summary).to_csv(o/'n1wake_22feature_summary.csv',index=False)
print('\nRESULT\n',json.dumps(obj,indent=2),flush=True)
