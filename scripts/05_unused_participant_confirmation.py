import gc
import hashlib
import io
import json
import zipfile
from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote

import mne
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

BASE_URL='https://physionet.org/files/sleep-edfx/1.0.0/'
SEED='20261108-n1-confirmation-v1'
STAGES=['W','N1','N2','N3','REM']
N_SC=15
N_ST=5


def metrics(y,pred):
    p,r,f,_=precision_recall_fscore_support(y,pred,labels=['N1'],zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)),
                macro_f1=float(f1_score(y,pred,labels=STAGES,average='macro',zero_division=0)),
                n1_precision=float(p[0]),n1_recall=float(r[0]),n1_f1=float(f[0]))


def get_training(feature_path,verified_zip):
    with np.load(feature_path,allow_pickle=False) as f:
        X=f['X'];y=f['y'];recordings=f['recordings'];people=f['participants'];names=f['feature_names']
    with zipfile.ZipFile(verified_zip) as z:
        with np.load(io.BytesIO(z.read('verified_epoch_indices.npz')),allow_pickle=False) as v:
            epoch=v['epoch_index'].copy()
            assert np.array_equal(recordings,v['recordings'])
            assert np.array_equal(people,v['participants'])
    if len(np.unique(people))!=50 or X.shape!=(110859,33):
        raise ValueError('Unexpected development dataset')
    keep=[i for i,n in enumerate(names) if str(n).startswith(('EEG_','EOG_'))]
    if len(keep)!=22:
        raise ValueError('Unexpected EEG/EOG feature schema')
    return X[:,keep].astype(np.float32),y.astype(str),recordings.astype(str),people.astype(str),epoch,keep,names


def with_previous_two(X,recordings,epoch):
    lookup={(str(rec),int(i)):j for j,(rec,i) in enumerate(zip(recordings,epoch))}
    if len(lookup)!=len(epoch):
        raise ValueError('Duplicate epoch key')
    previous=[];flags=[]
    for lag in (1,2):
        p=np.array([lookup.get((str(rec),int(i)-lag),-1) for rec,i in zip(recordings,epoch)],dtype=np.int32)
        ok=(p>=0)
        prev=X[np.where(ok,p,np.arange(len(X)))].copy()
        previous.append(prev);flags.append(ok[:,None].astype(np.float32))
    return np.column_stack([X,*previous,*flags]).astype(np.float32)


def list_edf_pairs(protocol):
    url=urljoin(BASE_URL,protocol+'/')
    response=requests.get(url,timeout=60);response.raise_for_status()
    soup=BeautifulSoup(response.text,'html.parser')
    names={unquote(Path(urlparse(a['href']).path).name) for a in soup.select('a[href]')}
    hyp={name.split('-')[0][:-1]:name for name in names if name.endswith('-Hypnogram.edf')}
    found=[]
    for psg in sorted(f for f in names if f.endswith('-PSG.edf')):
        rec=psg.split('-')[0];person=rec[:5]
        annotation=hyp.get(rec[:-1])
        if annotation:
            found.append(dict(person=person,recording=rec,psg=psg,hypnogram=annotation,directory=url,
                              protocol='SC' if protocol=='sleep-cassette' else 'ST'))
    return found


def rank(value):
    return hashlib.sha256((SEED+'|'+value).encode()).hexdigest()


def select_unused(existing):
    selected=[]
    allpairs=list_edf_pairs('sleep-cassette')+list_edf_pairs('sleep-telemetry')
    people={}
    for row in allpairs:
        if row['person'] not in existing:
            people.setdefault(row['person'],[]).append(row)
    for prot,n in [('SC',N_SC),('ST',N_ST)]:
        candidates=sorted((p for p in people if p.startswith(prot)),key=rank)
        if len(candidates)<n:
            raise RuntimeError(f'Insufficient unused {prot} people: {len(candidates)} available, {n} required')
        for person in candidates[:n]:
            selected.append(sorted(people[person],key=lambda x:rank(x['recording']))[0])
    if len(set(x['person'] for x in selected))!=N_SC+N_ST:
        raise ValueError('Duplicate independent participants')
    return selected


def download_to(url, destination):
    destination=Path(destination)
    if destination.exists() and destination.stat().st_size>0:
        return destination
    partial=destination.with_suffix(destination.suffix+'.part')
    with requests.get(url,stream=True,timeout=(30,180)) as response:
        response.raise_for_status()
        with open(partial,'wb') as target:
            for chunk in response.iter_content(1024*1024):
                if chunk:
                    target.write(chunk)
    partial.replace(destination)
    return destination


def signal_features(segment,sfreq):
    allfeatures=[]
    for signal in segment:
        mean=np.mean(signal);std=np.std(signal);var=np.var(signal)
        spec=np.fft.fft(signal);freq=np.fft.fftfreq(len(signal),1/sfreq)
        masks=[(freq>=.5)&(freq<=4),(freq>4)&(freq<=8),(freq>8)&(freq<=13),(freq>13)&(freq<=30)]
        abs_power=[np.sum(np.abs(spec[m])**2) for m in masks]
        total=sum(abs_power)
        relative=[p/total if total>0 else 0 for p in abs_power]
        allfeatures.extend([mean,std,var,*abs_power,*relative])
    return allfeatures


def process_edf(psg_path,hyp_path,recording):
    hyp=mne.read_annotations(str(hyp_path))
    raw=mne.io.read_raw_edf(str(psg_path),preload=True,verbose='ERROR')
    raw.set_annotations(hyp)
    eeg=next((c for c in raw.ch_names if 'EEG' in c.upper()),None)
    eog=next((c for c in raw.ch_names if 'EOG' in c.upper()),None)
    emg=next((c for c in raw.ch_names if 'EMG' in c.upper()),None)
    channels=[eeg,eog,emg]
    if any(x is None for x in channels):
        raise RuntimeError(f'Missing channel(s): {channels}')
    sfreq=raw.info['sfreq']
    duration=int(np.floor(raw.n_times/sfreq + 1e-8))
    mapping={'Sleep stage W':0,'Sleep stage 1':1,'Sleep stage 2':2,'Sleep stage 3':3,
             'Sleep stage 4':3,'Sleep stage R':5,'Movement':6,' arousal':6,
             'UNKNOWN':9,'Sleep stage ?':9,'Artefact':9,'Lights off':9,'Lights on':9}
    stage={0:'W',1:'N1',2:'N2',3:'N3',5:'REM'}
    truth=np.full(duration,9,dtype=np.int8)
    for onset,span,desc in zip(raw.annotations.onset,raw.annotations.duration,raw.annotations.description):
        start=int(onset);stop=int(onset+span)
        if start<duration:
            truth[start:min(stop,duration)]=mapping.get(desc,9)
    data=raw.get_data(picks=channels)
    samples=int(30*sfreq)
    count=data.shape[1]//samples
    X=[];y=[];index=[];invalid=[]
    for epoch in range(count):
        window=truth[epoch*30:(epoch+1)*30]
        scored=window[np.isin(window,[0,1,2,3,5])]
        if not len(scored):
            continue
        label=int(np.bincount(scored).argmax())
        if label not in stage:
            continue
        if len(window)!=30 or len(scored)!=30 or len(np.unique(scored))!=1:
            invalid.append(epoch)
        segment=data[:,epoch*samples:(epoch+1)*samples]
        X.append(signal_features(segment,sfreq));y.append(stage[label]);index.append(epoch)
    del data,raw
    gc.collect()
    if not X:
        raise RuntimeError('No labeled epochs')
    X=np.asarray(X,dtype=np.float64)
    if X.shape[1]!=33 or not np.isfinite(X).all():
        raise RuntimeError('Invalid features')
    if invalid:
        raise RuntimeError(f'{len(invalid)} retained epochs have incomplete/mixed annotations')
    return X,np.asarray(y),np.asarray(index,dtype=np.int32),channels,float(sfreq)


def run(feature_file,verified_zip,output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    X,y,rec,people,ep,keep,names=get_training(feature_file,verified_zip)
    selected=select_unused(set(people))
    (out/'preselected_holdout_manifest.json').write_text(json.dumps(dict(seed=SEED,
       selection_method='SHA256 sorted participants, first recording by SHA256; no outcome-based replacements',
       study='Sleep-EDF Expanded v1.0.0',training_people=len(np.unique(people)),
       expected_new_people=N_SC+N_ST,selection=selected),indent=2))
    print('Frozen unused cohort:',[(s['person'],s['recording']) for s in selected],flush=True)
    params=dict(n_estimators=300,max_depth=20,min_samples_split=5,min_samples_leaf=2,
                class_weight='balanced',random_state=42,n_jobs=-1)
    print('Training two frozen Random Forest models on all 50 development participants...',flush=True)
    base=RandomForestClassifier(**params).fit(X,y)
    temporal=RandomForestClassifier(**params).fit(with_previous_two(X,rec,ep),y)
    rawdir=out/'temporary_edf';rawdir.mkdir(exist_ok=True)
    featuredir=out/'new_features';featuredir.mkdir(exist_ok=True)
    quality=[];failures={}
    for i,row in enumerate(selected,start=1):
        opname=row['recording']
        saved=featuredir/f'{opname}.npz'
        try:
            if saved.exists():
                with np.load(saved,allow_pickle=False) as q:
                    xx=q['X'].copy();yy=q['y'].copy();ei=q['epoch_index'].copy()
                    channels=q['channels'].astype(str).tolist();sfreq=float(q['sfreq'])
            else:
                a=download_to(urljoin(row['directory'],row['psg']),rawdir/row['psg'])
                b=download_to(urljoin(row['directory'],row['hypnogram']),rawdir/row['hypnogram'])
                xx,yy,ei,channels,sfreq=process_edf(a,b,opname)
                np.savez_compressed(saved,X=xx,y=yy,epoch_index=ei,channels=np.asarray(channels),sfreq=sfreq)
            quality.append(dict(participant=row['person'],recording=opname,protocol=row['protocol'],
                                epochs=len(yy),channels='; '.join(channels),loaded_sfreq=sfreq,
                                unique_stages=';'.join(sorted(set(yy)))))
            print(f'{i}/{len(selected)} {opname}: {len(yy)} verified epochs',flush=True)
        except Exception as ex:
            failures[opname]=f'{type(ex).__name__}: {ex}'
            print(f'{i}/{len(selected)} {opname}: FAILED {ex}',flush=True)
        finally:
            for key in ['psg','hypnogram']:
                f=rawdir/row[key]
                if f.exists():
                    f.unlink()
                fp=rawdir/(row[key]+'.part')
                if fp.exists():
                    fp.unlink()
            gc.collect()
        (out/'download_and_extraction_status.json').write_text(json.dumps(dict(completed=quality,failures=failures),indent=2))
    pd.DataFrame(quality).to_csv(out/'new_recording_audit.csv',index=False)
    if failures:
        raise RuntimeError('Preselected holdout not complete. No replacements permitted. Review status JSON and rerun.')
    allX=[];ally=[];allrecordings=[];allpeople=[];allindexes=[]
    for row in selected:
        with np.load(featuredir/f"{row['recording']}.npz",allow_pickle=False) as q:
            xx=q['X'];yy=q['y'];ei=q['epoch_index']
            allX.append(xx[:,keep].astype(np.float32));ally.append(yy.astype(str));allindexes.append(ei)
            allrecordings.append(np.repeat(row['recording'],len(yy)))
            allpeople.append(np.repeat(row['person'],len(yy)))
    Xt=np.concatenate(allX);yt=np.concatenate(ally)
    rt=np.concatenate(allrecordings);pt=np.concatenate(allpeople);et=np.concatenate(allindexes)
    if set(np.unique(pt)) & set(np.unique(people)):
        raise RuntimeError('Holdout leaks training participants')
    base_pred=base.predict(Xt)
    temporal_pred=temporal.predict(with_previous_two(Xt,rt,et))
    preds=dict(RF_current=base_pred,RF_previous_two=temporal_pred)
    summary=[];person_metrics=[]
    for method,pred in preds.items():
        for protocol in ['ALL','SC','ST']:
            mask=np.ones(len(yt),dtype=bool) if protocol=='ALL' else np.char.startswith(rt,protocol)
            summary.append(dict(method=method,protocol=protocol,people=len(np.unique(pt[mask])),
                                n_epochs=int(mask.sum()),**metrics(yt[mask],pred[mask])))
        pd.DataFrame(confusion_matrix(yt,pred,labels=STAGES),index=STAGES,columns=STAGES).to_csv(out/f'confusion_{method}.csv')
        for person in np.unique(pt):
            mask=pt==person
            person_metrics.append(dict(person=person,method=method,protocol=person[:2],n_epochs=int(mask.sum()),
                                       **metrics(yt[mask],pred[mask])))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    pm=pd.DataFrame(person_metrics);pm.to_csv(out/'per_participant.csv',index=False)
    table=pm.pivot(index='person',columns='method',values=['accuracy','macro_f1','n1_f1','n1_precision','n1_recall'])
    rng=np.random.default_rng(20261108)
    bootrows=[]
    for met in ['accuracy','macro_f1','n1_f1','n1_precision','n1_recall']:
        diff=(table[(met,'RF_previous_two')]-table[(met,'RF_current')]).to_numpy()
        boot=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
        bootrows.append(dict(metric=met,mean_participant_difference=float(diff.mean()),
                             ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975)),
                             people_better=int((diff>0).sum()),people_worse=int((diff<0).sum())))
    pd.DataFrame(bootrows).to_csv(out/'paired_participant_bootstrap.csv',index=False)
    np.savez_compressed(out/'independent_predictions.npz',y=yt,recordings=rt,participants=pt,
                        epoch_index=et,**preds)
    (out/'evaluation_metadata.json').write_text(json.dumps(dict(dataset='Sleep-EDF Expanded v1.0.0',
       development_people=50,confirmed_new_people=len(np.unique(pt)),development_count=len(y),
       confirmed_new_epochs=len(yt),methods='RF current 22 EEG/EOG vs previous 2 (68 dimensions)',
       no_holdout_tuning=True,selection_seed=SEED,rf_settings=params),indent=2))
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
