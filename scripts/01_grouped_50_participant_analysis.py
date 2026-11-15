import os, json, time, gc
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, roc_auc_score

SOURCE='/mnt/data/sleep_staging_combined_50people.npz'
OUT=Path('/mnt/data/sleep_staging_results_50');OUT.mkdir(exist_ok=True)
t0=time.time()
d=np.load(SOURCE,allow_pickle=False)
X=d['X'].astype(np.float32); y=d['y']; groups=d['participants']; rec=d['recordings']; features=d['feature_names']
assert X.shape[1]==len(features)==33
assert len(X)==len(y)==len(groups)==len(rec)
assert len(set(groups))==50 and len(set(rec))==51
assert np.isfinite(X).all()
labels5=['W','N1','N2','N3','REM'];labels4=['W','N2','N3','REM']
map_W=lambda a: np.where(a=='N1','W',a)
map_N2=lambda a: np.where(a=='N1','N2',a)
strategies=['Original 5-stage','N1 merged with Wake','N1 merged with N2']
args=dict(n_estimators=300,max_depth=20,min_samples_split=5,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=4)

results={name:np.empty(y.shape,dtype='<U3') for name in strategies}
confidence=np.zeros(len(y),dtype=np.float32)
proba_W=np.zeros(len(y),dtype=np.float32);proba_N1=np.zeros(len(y),dtype=np.float32)
foldid=np.empty(len(y),dtype='int16')
fold_entries=[]
protocol=np.where(np.char.startswith(groups,'SC'),'SC','ST')
for fold,(tr,te) in enumerate(GroupKFold(n_splits=5).split(X,y,groups),1):
    assert set(groups[tr]).isdisjoint(groups[te])
    foldid[te]=fold
    print(f'FOLD {fold}/5: {len(tr)} train epochs / {len(te)} held-out epochs / {len(set(groups[te]))} people; protocols SC={len(set(groups[te][protocol[te]=="SC"]))} ST={len(set(groups[te][protocol[te]=="ST"]))}',flush=True)
    for name in strategies:
        t=time.time()
        if name=='Original 5-stage':
            y_model=y
        elif name=='N1 merged with Wake':
            y_model=map_W(y)
        else:
            y_model=map_N2(y)
        model=RandomForestClassifier(**args)
        model.fit(X[tr],y_model[tr])
        pred=model.predict(X[te]);results[name][te]=pred
        fold_entries.append({'fold':fold,'strategy':name,'accuracy':float(accuracy_score(y_model[te],pred)),
               'macro_f1':float(f1_score(y_model[te],pred,average='macro',zero_division=0)),
               'n_train':len(tr),'n_test':len(te),'held_out_participants':','.join(sorted(set(groups[te])))})
        if name=='Original 5-stage':
            p=model.predict_proba(X[te])
            confidence[te]=p.max(axis=1).astype('float32')
            proba_W[te]=p[:,np.where(model.classes_=='W')[0][0]]
            proba_N1[te]=p[:,np.where(model.classes_=='N1')[0][0]]
        print(f'   {name}: accuracy={fold_entries[-1]["accuracy"]:.4f}, macro_f1={fold_entries[-1]["macro_f1"]:.4f}, fit+infer={time.time()-t:.1f}s',flush=True)
        del model;gc.collect()
    print(f'Finished fold {fold} elapsed {time.time()-t0:.1f}s',flush=True)


metrics=[]
y4W=map_W(y); y4N2=map_N2(y)
p5=results[strategies[0]];pW=results[strategies[1]];pN2=results[strategies[2]]
for method, truth, pred, grouping in [
    ('Original model / 5-stage task',y,p5,'five_stage'),
    ('Original model remapped / N1-to-W task',y4W,map_W(p5),'n1_wake_task'),
    ('Retrained N1-Wake model / N1-to-W task',y4W,pW,'n1_wake_task'),
    ('Original model remapped / N1-to-N2 task',y4N2,map_N2(p5),'n1_n2_task'),
    ('Retrained N1-N2 model / N1-to-N2 task',y4N2,pN2,'n1_n2_task'),
]:
    metrics.append({'method':method,'comparison_task':grouping,'accuracy':float(accuracy_score(truth,pred)),
     'macro_f1':float(f1_score(truth,pred,average='macro',zero_division=0)),
     'weighted_f1':float(f1_score(truth,pred,average='weighted',zero_division=0))})
pd.DataFrame(metrics).to_csv(OUT/'primary_metrics.csv',index=False)
pd.DataFrame(fold_entries).to_csv(OUT/'fold_metrics.csv',index=False)

part_results=[]
for person in np.unique(groups):
    idx=np.where(groups==person)[0]
    sub={'participant':person,'protocol':person[:2],'n_epochs':len(idx),'n_recordings':len(np.unique(rec[idx]))}
    for k,truth,pred in [
        ('five_stage',y,p5),('five_remapped_W',y4W,map_W(p5)),('merged_W',y4W,pW),
        ('five_remapped_N2',y4N2,map_N2(p5)),('merged_N2',y4N2,pN2),
    ]:
        sub[k+'_accuracy']=float(accuracy_score(truth[idx],pred[idx]))
        sub[k+'_macro_f1']=float(f1_score(truth[idx],pred[idx],labels=labels5 if k=='five_stage' else labels4,
                                              average='macro',zero_division=0))
    sub['wake_accuracy_change']=sub['merged_W_accuracy']-sub['five_remapped_W_accuracy']
    sub['n2_accuracy_change']=sub['merged_N2_accuracy']-sub['five_remapped_N2_accuracy']
    part_results.append(sub)
parts=pd.DataFrame(part_results);parts.to_csv(OUT/'per_participant_metrics.csv',index=False)


rng=np.random.default_rng(20261107)
boot={}
for typ,field in [('N1-Wake','wake_accuracy_change'),('N1-N2','n2_accuracy_change')]:
    delta=parts[field].to_numpy()
    draw=rng.choice(delta,size=(10000,len(delta)),replace=True).mean(axis=1)
    boot[typ]={'participant_mean_paired_difference':float(delta.mean()), 'participant_median_paired_difference':float(np.median(delta)),
          'participant_bootstrap_95pct_ci':[float(v) for v in np.percentile(draw,[2.5,97.5])],
          'n_participants_positive':int((delta>0).sum()), 'n_participants':len(delta)}
(OUT/'bootstrap_summary.json').write_text(json.dumps(boot,indent=2))


cm=confusion_matrix(y,p5,labels=labels5)
pd.DataFrame(cm,index=labels5,columns=labels5).to_csv(OUT/'confusion_original_5.csv')
pd.DataFrame(confusion_matrix(y4W,pW,labels=labels4),index=labels4,columns=labels4).to_csv(OUT/'confusion_n1_wake_4.csv')
pd.DataFrame(confusion_matrix(y4N2,pN2,labels=labels4),index=labels4,columns=labels4).to_csv(OUT/'confusion_n1_n2_4.csv')
error=p5!=y
n1error=error & (y=='N1')
error_audit={'total_five_stage_errors':int(error.sum()),'errors_true_N1':int(n1error.sum()),
 'fraction_errors_from_true_N1':float(n1error.sum()/error.sum()),
 'N1_recall':float(cm[1,1]/cm[1].sum()),
 'N1_support':int((y=='N1').sum()), 'overall_error_rate':float(error.mean())}
(OUT/'error_audit.json').write_text(json.dumps(error_audit,indent=2))


review_rows=[]
for threshold in [0.50,0.60,0.70,0.80,0.90]:
    flag=confidence<threshold
    accepted=~flag
    review_rows.append({'policy':f'max P(stage) < {threshold:.2f}',
       'fraction_flagged':float(flag.mean()),'flagged_epochs':int(flag.sum()),
       'fraction_errors_captured':float((error & flag).sum()/error.sum()),
       'flagged_error_rate':float(error[flag].mean()) if flag.any() else None,
       'accepted_accuracy':float(accuracy_score(y[accepted],p5[accepted])) if accepted.any() else None,
       'accepted_macro_f1':float(f1_score(y[accepted],p5[accepted],labels=labels5,average='macro',zero_division=0)) if accepted.any() else None,
       'fraction_N1_epochs_flagged':float(flag[y=='N1'].mean())})

for gap in [0.10,0.20,0.30]:
    flag=(np.isin(p5,['W','N1']))&(np.abs(proba_W-proba_N1)<gap)
    accepted=~flag
    review_rows.append({'policy':f'pred W/N1 and |P(W)-P(N1)| < {gap:.2f}',
       'fraction_flagged':float(flag.mean()),'flagged_epochs':int(flag.sum()),
       'fraction_errors_captured':float((error&flag).sum()/error.sum()),
       'flagged_error_rate':float(error[flag].mean()) if flag.any() else None,
       'accepted_accuracy':float(accuracy_score(y[accepted],p5[accepted])) if accepted.any() else None,
       'accepted_macro_f1':float(f1_score(y[accepted],p5[accepted],labels=labels5,average='macro',zero_division=0)) if accepted.any() else None,
       'fraction_N1_epochs_flagged':float(flag[y=='N1'].mean())})
pd.DataFrame(review_rows).to_csv(OUT/'exploratory_selective_review.csv',index=False)


rows=[]
for record in np.unique(rec):
    take=rec==record
    true_mins=float((y[take]!='W').sum()*0.5)
    rec5_mins=float((p5[take]!='W').sum()*0.5)
    recW_mins=float(np.isin(pW[take],['N2','N3','REM']).sum()*0.5)
    rows.append({'recording':record,'participant':groups[take][0], 'n_retained_epochs':int(take.sum()),
       'N1_reference_minutes':float((y[take]=='N1').sum()*0.5),
       'reference_scored_sleep_minutes':true_mins,
       'five_stage_scored_sleep_minutes':rec5_mins,
       'n1_wake_scored_sleep_minutes':recW_mins,
       'five_stage_error_minutes':rec5_mins-true_mins,
       'n1_wake_error_minutes':recW_mins-true_mins})
dur=pd.DataFrame(rows);dur.to_csv(OUT/'retained_epoch_sleep_duration_audit.csv',index=False)


pred_df=pd.DataFrame({'recording':rec,'participant':groups,'fold':foldid,'true_stage':y,
    'pred_original_5':p5,'pred_merged_W':pW,'pred_merged_N2':pN2,
    'max_pred_confidence_original':confidence,'proba_W_original':proba_W,'proba_N1_original':proba_N1})
pred_df.to_csv(OUT/'out_of_fold_predictions.csv.gz',compression='gzip',index=False)


manifest={'source':'sleep_staging_combined_50people.npz','n_epochs':len(X),'n_participants':len(np.unique(groups)),
          'n_recordings':len(np.unique(rec)),'n_features':X.shape[1],
          'n_stages_original':5,'classes':labels5,'cv':'GroupKFold(n_splits=5) grouped by participants',
          'rf_hyperparameters':args, 'no_hyperparameter_tuning_in_this_run':True,
          'limitations':['9 original study participants contributed to prior model choice','No original epoch time indices or raw EEG','No external-dataset validation',
                         'Confidence values are uncalibrated RF vote fractions','Review policies exploratory; not prospectively or clinically validated']}
(OUT/'methodology.json').write_text(json.dumps(manifest,indent=2))
print('\nPRIMARY METRICS\n',pd.DataFrame(metrics).to_string(index=False),flush=True)
print('\nPAIRED DIFFERENCES / 95% bootstrap',json.dumps(boot,indent=2),flush=True)
print('\nN1 ERROR AUDIT',json.dumps(error_audit,indent=2),flush=True)
print('\nEXPLORATORY REVIEW\n',pd.DataFrame(review_rows).to_string(index=False),flush=True)
print('\nSLEEP DURATION mean abs error in minutes: F5=',dur['five_stage_error_minutes'].abs().mean(), 'N1-W=',dur['n1_wake_error_minutes'].abs().mean(),flush=True)
print('ALL DONE. Elapsed secs:',round(time.time()-t0,1),flush=True)
