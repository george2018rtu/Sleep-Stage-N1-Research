r"""Post hoc reconstruction + independent numerical audit of frozen confirmation cohort.
Run from C:\Research\SleepStaging with the reproduction Python environment.
Does not select participants, tune, or modify archived results.
"""
import argparse
import ast
import gc
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import urljoin

import mne
import numpy as np
import pandas as pd
import requests
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = 'https://physionet.org/files/sleep-edfx/1.0.0/'
FEATURE_KINDS = ('mean','std','var','delta_abs','theta_abs','alpha_abs','beta_abs','delta_rel','theta_rel','alpha_rel','beta_rel')
REL_TOL = 1e-5
ABS_TOL = np.array(([1e-11,1e-11,1e-15]+[1e-10]*4+[1e-6]*4)*2, dtype=np.float64)
STAGES = ['W','N1','N2','N3','REM']
PARAMS = dict(n_estimators=300,max_depth=20,min_samples_split=5,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=-1)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def require(test,message):
    if not test: raise RuntimeError(message)

def write_json(path,obj):
    t=path.with_suffix(path.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2),encoding='utf8'); t.replace(path)

def save_npz(path,**values):
    t=path.with_suffix('.tmp.npz'); np.savez_compressed(t,**values); t.replace(path)

def notebook_defs(path,names,correct_duration=False):
    """Execute only named function definitions from trusted local study notebooks.
    No notebook top-level training, selection, uploads or shell commands are executed.
    """
    obj=json.loads(path.read_text(encoding='utf-8-sig'))
    found={}
    for cell in obj['cells']:
        if cell['cell_type']!='code': continue
        source=''.join(cell['source'])
        if not any('def '+name+'(' in source for name in names): continue
        # Target function cells are plain Python, not Colab magic cells.
        tree=ast.parse(source)
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in names:
                require(node.name not in found,'Duplicate source function '+node.name)
                found[node.name]=node
    require(set(found)==set(names),f'Missing functions in {path}: {set(names)-set(found)}')
    if correct_duration:
        node=found['process_edf']; matches=[]
        for child in ast.walk(node):
            if isinstance(child,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='duration' for t in child.targets): matches.append(child)
        require(len(matches)==1,'Unexpected duration assignment')
        expr=ast.dump(matches[0].value,include_attributes=False)
        old=ast.parse('int(raw.times[-1])',mode='eval').body
        new=ast.parse('int(np.floor(raw.n_times/sfreq + 1e-8))',mode='eval').body
        require(expr in (ast.dump(old,include_attributes=False),ast.dump(new,include_attributes=False)),'Unexpected duration rule')
        matches[0].value=new
    for name in names:
        module=ast.Module(body=[found[name]],type_ignores=[])
        ast.fix_missing_locations(module)
        exec(compile(module,str(path),'exec'),globals())

def archive_npz(path,member):
    with zipfile.ZipFile(path) as z:
        with np.load(io.BytesIO(z.read(member)),allow_pickle=False) as d:
            return {k:d[k].copy() for k in d.files}

def fetch(session,url,path,expected_hashes):
    rel=url.removeprefix(BASE_URL)
    require(url.startswith(BASE_URL) and '..' not in rel,'Unexpected source URL '+url)
    partial=path.with_suffix(path.suffix+'.part')
    with session.get(url,stream=True,timeout=(30,180)) as response:
        response.raise_for_status()
        with partial.open('wb') as f:
            for chunk in response.iter_content(1024*1024):
                if chunk: f.write(chunk)
    require(partial.stat().st_size>=256,'Incomplete EDF')
    digest=sha(partial); expected=expected_hashes.get(rel)
    require(expected is None or expected==digest,'Source checksum mismatch: '+rel)
    partial.replace(path)
    return digest, expected is not None

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--confirmation-notebook',type=Path,default=Path.home()/'Downloads'/'N1_Unused_Participants_Confirmation_Colab_fresh_copy.ipynb')
    p.add_argument('--audit-notebook',type=Path,default=Path.home()/'Downloads'/'SleepStaging_Independent_EEG_EOG_Feature_Audit_Colab.ipynb')
    p.add_argument('--output',type=Path,default=Path('v19_confirmation_feature_audit_results'))
    args=p.parse_args(); out=args.output; out.mkdir(parents=True,exist_ok=True)
    cache=out/'recording_checkpoints'; cache.mkdir(exist_ok=True)
    rawdir=out/'temporary_edf'; rawdir.mkdir(exist_ok=True)
    dev=Path('sleep_staging_combined_50people.npz'); timing=Path('n1_verified_temporal_results.zip'); hold=Path('n1_independent_cohort_results.zip')
    paths=[dev,timing,hold,args.confirmation_notebook,args.audit_notebook]
    for f in paths: require(f.is_file(),f'Missing input {f}')
    require(sklearn.__version__=='1.6.1' and np.__version__=='2.4.6' and pd.__version__=='2.2.3','Use the isolated reproduction environment (NumPy 2.4.6, pandas 2.2.3, sklearn 1.6.1)')
    notebook_defs(args.confirmation_notebook,['signal_features','process_edf','get_training','with_previous_two'],True)
    notebook_defs(args.audit_notebook,['text_field','edf_header','volts_multiplier','extract_channel','independent_features','session_with_retries','source_sha256'])
    with zipfile.ZipFile(hold) as z:
        manifest=json.loads(z.read('preselected_holdout_manifest.json'))
        meta=json.loads(z.read('evaluation_metadata.json'))
    selected=manifest['selection']; old=archive_npz(hold,'independent_predictions.npz')
    X,y,rec,people,ep,keep,names=get_training(dev,timing)
    require(len(selected)==20 and len({s['person'] for s in selected})==20 and len({s['recording'] for s in selected})==20,'Unexpected manifest size')
    require(sum(s['protocol']=='SC' for s in selected)==15 and sum(s['protocol']=='ST' for s in selected)==5,'Unexpected manifest protocol counts')
    require(not set(people)&{s['person'] for s in selected},'Development/confirmation overlap')
    require(set(old['recordings'])=={s['recording'] for s in selected} and set(old['participants'])=={s['person'] for s in selected},'Archived cohort differs from manifest')
    require(len(old['y'])==45808 and len({(str(r),int(e)) for r,e in zip(old['recordings'],old['epoch_index'])})==45808,'Unexpected archived epoch count or duplicate keys')
    require(meta['rf_settings']==PARAMS and meta['no_holdout_tuning'] is True,'Archived model settings differ')
    selected_names=np.asarray(names)[keep].astype(str)
    require([n.split('_',2)[2] for n in selected_names]==list(FEATURE_KINDS)*2,'Unexpected feature order')
    receipt=dict(inputs={str(f):sha(f) for f in paths},script_sha256=sha(Path(__file__)),python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,mne=mne.__version__,model=PARAMS,relative_tolerance=REL_TOL,absolute_tolerances=ABS_TOL.tolist(),near_flat_threshold=1e-30,reference='reconstructed MNE/full FFT features; original feature matrix unavailable',duration='corrected sample-count rule',cohort='frozen archived selection; no tuning or replacements')
    rp=out/'run_receipt.json'
    if rp.exists(): require(json.loads(rp.read_text())==receipt,'Receipt changed; use a new output folder to avoid mixing checkpoints')
    else: write_json(rp,receipt)
    session=session_with_retries(); checksums=source_sha256(session)
    rows=[]; featrows=[]; mismatches=[]; failures={}; reference=np.full((len(old['y']),22),np.nan,dtype=np.float64); independent=reference.copy()
    for number,row in enumerate(selected,1):
        recording=row['recording']; cp=cache/(recording+'.npz'); subset=np.flatnonzero(old['recordings']==recording)
        paths_to_clean=[]
        try:
            require(len(subset)>0 and np.all(old['participants'][subset]==row['person']),'Archived participant mismatch')
            require(np.all(np.diff(old['epoch_index'][subset])>0),'Epoch indices not increasing')
            if cp.exists():
                with np.load(cp,allow_pickle=False) as d: vals={k:d[k].copy() for k in d.files}
                require(np.array_equal(vals['epoch_index'],old['epoch_index'][subset]) and np.array_equal(vals['y'],old['y'][subset]),'Checkpoint row alignment mismatch')
            else:
                a=rawdir/row['psg']; b=rawdir/row['hypnogram']; paths_to_clean=[a,b,a.with_suffix(a.suffix+'.part'),b.with_suffix(b.suffix+'.part')]
                ph,pverified=fetch(session,urljoin(row['directory'],row['psg']),a,checksums)
                hh,hverified=fetch(session,urljoin(row['directory'],row['hypnogram']),b,checksums)
                xx,yy,ei,channels,sfreq=process_edf(a,b,recording)
                require(np.array_equal(ei,old['epoch_index'][subset]) and np.array_equal(yy,old['y'][subset]),'Reconstructed epoch indices or labels differ from archive')
                require(sfreq==100.0,'Unexpected MNE sampling rate')
                header=edf_header(a)
                eeg_id=next(i for i,c in enumerate(header['channels']) if 'EEG' in c['label'].upper())
                eog_id=next(i for i,c in enumerate(header['channels']) if 'EOG' in c['label'].upper())
                require([header['channels'][i]['label'] for i in (eeg_id,eog_id)]==list(channels[:2]),'Decoder channel selection differs')
                eeg,_=extract_channel(a,header,eeg_id); eog,_=extract_channel(a,header,eog_id)
                direct=independent_features((eeg,eog),ei,sample_rate=100)
                del eeg,eog
                vals=dict(X=xx[:,keep],independent=direct,y=yy,epoch_index=ei,psg_sha256=np.array(ph),hyp_sha256=np.array(hh),psg_verified=np.array(pverified),hyp_verified=np.array(hverified))
                save_npz(cp,**vals)
            a22=vals['X']; b22=vals['independent']; require(a22.shape==b22.shape==(len(subset),22),'Feature shape mismatch')
            require(np.isfinite(a22).all() and np.isfinite(b22).all(),'Nonfinite feature value')
            reference[subset]=a22; independent[subset]=b22
            diff=np.abs(a22-b22); allowed=ABS_TOL[None,:]+REL_TOL*np.abs(a22); bad=diff>allowed
            near_a=np.column_stack([a22[:,3:7].sum(1)<1e-30,a22[:,14:18].sum(1)<1e-30])
            near_b=np.column_stack([b22[:,3:7].sum(1)<1e-30,b22[:,14:18].sum(1)<1e-30])
            for c,name in enumerate(selected_names):
                featrows.append(dict(recording=recording,feature=name,n_epochs=len(subset),n_failed_values=int(bad[:,c].sum()),max_abs_difference=float(diff[:,c].max()),max_tolerance_ratio=float((diff[:,c]/allowed[:,c]).max()),abs_tol=float(ABS_TOL[c]),rel_tol=REL_TOL))
            n_edge=0
            for r,c in np.argwhere(bad):
                edge=bool(c%11>=7 and near_a[r,c//11] and near_b[r,c//11]); n_edge+=int(edge)
                mismatches.append(dict(recording=recording,epoch_index=int(old['epoch_index'][subset[r]]),feature=selected_names[c],reference=float(a22[r,c]),independent=float(b22[r,c]),absolute_difference=float(diff[r,c]),allowed_difference=float(allowed[r,c]),near_flat_ratio=edge))
            rows.append(dict(recording=recording,participant=row['person'],status='PASS' if not bad.any() else 'MISMATCH',epochs=len(subset),values=int(a22.size),mismatched_values=int(bad.sum()),mismatched_epochs=int(bad.any(axis=1).sum()),near_flat_ratio_mismatches=n_edge,other_mismatches=int(bad.sum())-n_edge,psg_sha256=str(vals['psg_sha256']),hyp_sha256=str(vals['hyp_sha256']),psg_checksum_verified=bool(vals['psg_verified']),hyp_checksum_verified=bool(vals['hyp_verified'])))
            print(f'{number}/20 {recording}: {rows[-1]["status"]}; {len(subset)} epochs, {int(bad.sum())} mismatches',flush=True)
        except Exception as e:
            failures[recording]=f'{type(e).__name__}: {e}'; print(f'{number}/20 {recording}: ERROR {failures[recording]}',flush=True)
        finally:
            for path in paths_to_clean: path.unlink(missing_ok=True)
            gc.collect()
        pd.DataFrame(rows).to_csv(out/'recording_audit.csv',index=False)
        pd.DataFrame(featrows).to_csv(out/'per_feature_audit.csv',index=False)
        pd.DataFrame(mismatches,columns=['recording','epoch_index','feature','reference','independent','absolute_difference','allowed_difference','near_flat_ratio']).to_csv(out/'mismatch_values.csv',index=False)
        write_json(out/'failures.json',failures)
    summary=dict(recordings_expected=20,recordings_completed=len(rows),recordings_failed=len(failures),epochs_compared=sum(r['epochs'] for r in rows),values_compared=sum(r['values'] for r in rows),mismatched_values=sum(r['mismatched_values'] for r in rows),mismatched_epochs=sum(r['mismatched_epochs'] for r in rows),near_flat_ratio_mismatches=sum(r['near_flat_ratio_mismatches'] for r in rows),other_mismatches=sum(r['other_mismatches'] for r in rows),psg_checksums_verified=sum(r['psg_checksum_verified'] for r in rows),hypnogram_checksums_verified=sum(r['hyp_checksum_verified'] for r in rows),reference='reconstructed, not original archived features',prediction_reproduction='not yet run')
    summary['complete']=len(rows)==20 and not failures and summary['values_compared']==1007776
    summary['numerical_all_values_match']=summary['complete'] and summary['mismatched_values']==0
    write_json(out/'audit_summary.json',summary)
    require(summary['complete'],'Incomplete cohort; inspect failures and rerun same command. No replacements.')
    save_npz(out/'reconstructed_features.npz',X=reference,independent_X=independent,feature_names=selected_names,**{k:old[k] for k in ['y','recordings','participants','epoch_index']})
    print('Refitting two fixed RF models on development data only, to check archived confirmation predictions.',flush=True)
    predrows=[]; predictions={}
    for method in ['RF_current','RF_previous_two']:
        train=X if method=='RF_current' else with_previous_two(X,rec,ep)
        clf=RandomForestClassifier(**PARAMS).fit(train,y)
        for source,mat in [('reconstructed',reference),('independent',independent)]:
            test=mat.astype(np.float32)
            if method=='RF_previous_two': test=with_previous_two(test,old['recordings'],old['epoch_index'])
            pred=clf.predict(test); predictions[method+'_'+source]=pred
            predrows.append(dict(method=method,source=source,n_epochs=len(pred),identical_to_archive=int((pred==old[method]).sum()),different_from_archive=int((pred!=old[method]).sum()),accuracy=float(accuracy_score(old['y'],pred)),macro_f1=float(f1_score(old['y'],pred,labels=STAGES,average='macro',zero_division=0)),n1_f1=float(f1_score(old['y'],pred,labels=['N1'],average='macro',zero_division=0))))
        del clf,train; gc.collect()
    pd.DataFrame(predrows).to_csv(out/'prediction_comparison.csv',index=False)
    save_npz(out/'prediction_comparison.npz',**old,**predictions)
    summary['prediction_reproduction']=all(r['different_from_archive']==0 for r in predrows if r['source']=='reconstructed')
    summary['independent_predictions_match_archive']=all(r['different_from_archive']==0 for r in predrows if r['source']=='independent')
    summary['qualified_numerical_agreement']=summary['complete'] and summary['other_mismatches']==0
    write_json(out/'audit_summary.json',summary)
    print(pd.DataFrame(predrows).to_string(index=False)); print(json.dumps(summary,indent=2)); print('Results:',out.resolve())

if __name__=='__main__': main()
