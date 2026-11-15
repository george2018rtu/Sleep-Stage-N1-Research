import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_EPOCHS = 12
PATIENCE = 3
HIDDEN_SIZE = 128
BATCH_SIZE = 1024 if DEVICE == 'cuda' else 512
SEED = 20261108


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class StageLSTM(nn.Module):
    def __init__(self, input_size=23):
        super().__init__()
        self.sequence = nn.LSTM(input_size, HIDDEN_SIZE, num_layers=2, dropout=0.2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HIDDEN_SIZE, 32), nn.ReLU(), nn.Linear(32, 5))

    def forward(self, x):
        states, _ = self.sequence(x)
        return self.head(states[:, -1, :])


def score(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], zero_division=0)
    return dict(accuracy=float(accuracy_score(y_true, y_pred)),
                macro_f1=float(f1_score(y_true, y_pred, labels=list(range(5)), average='macro', zero_division=0)),
                n1_precision=float(p[0]), n1_recall=float(r[0]), n1_f1=float(f[0]))


def read_inputs(feature_path, index_zip, rf_zip):
    with np.load(feature_path, allow_pickle=False) as z:
        X=z['X']; labels=z['y'].astype(str); recordings=z['recordings'].astype(str)
        people=z['participants'].astype(str); feature_names=z['feature_names'].astype(str)
    with zipfile.ZipFile(index_zip) as z:
        with np.load(io.BytesIO(z.read('verified_epoch_indices.npz')), allow_pickle=False) as v:
            epoch_index=v['epoch_index'].copy()
            assert np.array_equal(recordings, v['recordings'])
            assert np.array_equal(people, v['participants'])
    with zipfile.ZipFile(rf_zip) as z:
        with np.load(io.BytesIO(z.read('out_of_fold_predictions.npz')), allow_pickle=False) as p:
            assert np.array_equal(labels, p['y'])
            assert np.array_equal(recordings, p['recordings'])
            assert np.array_equal(epoch_index, p['epoch_index'])
            rf_current=p['EEG_EOG_current'].astype(str).copy()
            rf_context=p['EEG_EOG_previous_two'].astype(str).copy()
    mask=np.array([n.startswith('EEG_') or n.startswith('EOG_') for n in feature_names])
    if mask.sum()!=22 or len(labels)!=110859 or len(np.unique(people))!=50:
        raise ValueError('Unexpected feature dimension or cohort size')
    XX=X[:,mask].astype(np.float32)
    if not np.isfinite(XX).all():
        raise ValueError('Features have nonfinite values')
    lookup={(str(recording),int(epoch)):i for i,(recording,epoch) in enumerate(zip(recordings,epoch_index))}
    if len(lookup)!=len(labels):
        raise ValueError('Duplicate (recording, epoch) indices')
    current=np.arange(len(labels), dtype=np.int32)
    prior1=np.array([lookup.get((rec,int(t)-1),i) for i,(rec,t) in enumerate(zip(recordings,epoch_index))],dtype=np.int32)
    prior2=np.array([lookup.get((rec,int(t)-2),i) for i,(rec,t) in enumerate(zip(recordings,epoch_index))],dtype=np.int32)
    present1=(prior1!=current).astype(np.float32)
    present2=(prior2!=current).astype(np.float32)
    stages=np.array([STAGES.index(v) for v in labels], dtype=np.int64)
    return XX,stages,recordings,people,[prior2,prior1,current],[present2,present1,np.ones(len(stages),dtype=np.float32)],rf_current,rf_context


def make_arrays(scaled, positions, presence, temporal):
    chosen=[0,1,2] if temporal else [2]
    blocks=[np.column_stack((scaled[positions[j]],presence[j])) for j in chosen]
    return np.stack(blocks,axis=1).astype(np.float32)


def batch_predict(model, features):
    loader=DataLoader(TensorDataset(torch.from_numpy(features)), batch_size=BATCH_SIZE, shuffle=False)
    model.eval(); parts=[]
    with torch.no_grad():
        for (xx,) in loader:
            parts.append(model(xx.to(DEVICE)).argmax(1).cpu().numpy())
    return np.concatenate(parts)


def fit_epoch(model, loader, loss_fn, optimizer):
    model.train()
    for features, target in loader:
        features=features.to(DEVICE);target=target.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        loss=loss_fn(model(features),target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
        optimizer.step()


def train_epochs(X, y, indices, epochs, seed):
    seed_everything(seed)
    model=StageLSTM().to(DEVICE)
    counts=np.bincount(y[indices],minlength=5).astype(np.float32)
    if (counts==0).any():
        raise ValueError('Training split is missing a stage')
    weights=(1/np.sqrt(counts/counts.sum())).astype(np.float32)
    weights/=weights.mean()
    loss_fn=nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(DEVICE))
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    loader=DataLoader(TensorDataset(torch.from_numpy(X[indices]),torch.from_numpy(y[indices])),
                      batch_size=BATCH_SIZE, shuffle=True)
    for _ in range(epochs):
        fit_epoch(model,loader,loss_fn,optimizer)
    return model


def select_epoch(X,y,train_index,validation_index,seed):
    seed_everything(seed)
    model=StageLSTM().to(DEVICE)
    counts=np.bincount(y[train_index],minlength=5).astype(np.float32)
    if (counts==0).any():
        raise ValueError('Inner training split is missing a stage')
    weights=(1/np.sqrt(counts/counts.sum())).astype(np.float32)
    weights/=weights.mean()
    loss_fn=nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(DEVICE))
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    loader=DataLoader(TensorDataset(torch.from_numpy(X[train_index]),torch.from_numpy(y[train_index])),
                      batch_size=BATCH_SIZE,shuffle=True)
    best_score=-1; best_epoch=1; stale=0; history=[]
    for epoch in range(1,MAX_EPOCHS+1):
        fit_epoch(model,loader,loss_fn,optimizer)
        pred=batch_predict(model,X[validation_index])
        result=score(y[validation_index],pred)
        history.append(dict(epoch=epoch,**result))
        if result['macro_f1']>best_score+0.0001:
            best_score=result['macro_f1'];best_epoch=epoch;stale=0
        else:
            stale+=1
            if stale>=PATIENCE:
                break
    return best_epoch,history


def run(feature_file,index_zip,rf_zip,output_dir,quick_test=False):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    XX,y,recordings,people,positions,presence,rf_current,rf_context=read_inputs(feature_file,index_zip,rf_zip)
    if DEVICE=='cpu':
        torch.set_num_threads(min(4,torch.get_num_threads()))
    cv=GroupKFold(n_splits=5)
    fold_rows=[];hist_rows=[]
    model_names=['LSTM_current','LSTM_previous_two']
    out={name:np.full(len(y),-1,dtype=np.int64) for name in model_names}
    oof_folds=np.zeros(len(y),dtype=np.int32)
    n_done=0
    for fold,(tr,te) in enumerate(cv.split(XX,y,groups=people),start=1):
        assert not (set(people[tr]) & set(people[te]))
        inner=GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=SEED+fold)
        inner_train,inner_val=next(inner.split(XX[tr],y[tr],groups=people[tr]))
        inner_train_idx=tr[inner_train];inner_val_idx=tr[inner_val]
        assert not (set(people[inner_train_idx]) & set(people[inner_val_idx]))
        for mi,name in enumerate(model_names):
            scaler_inner=StandardScaler().fit(XX[inner_train_idx]);scaled_inner=scaler_inner.transform(XX).astype(np.float32)
            tensor_inner=make_arrays(scaled_inner,positions,presence,temporal=mi==1)
            best_epoch,history=select_epoch(tensor_inner,y,inner_train_idx,inner_val_idx,seed=SEED+fold*10+mi)
            for row in history:
                hist_rows.append(dict(fold=fold,method=name,**row))
            del tensor_inner,scaled_inner
            scaler_final=StandardScaler().fit(XX[tr]);scaled_final=scaler_final.transform(XX).astype(np.float32)
            tensor_final=make_arrays(scaled_final,positions,presence,temporal=mi==1)
            model=train_epochs(tensor_final,y,tr,best_epoch,seed=SEED+fold*100+mi)
            preds=batch_predict(model,tensor_final[te])
            out[name][te]=preds
            vals=score(y[te],preds)
            fold_rows.append(dict(fold=fold,method=name,epochs_selected=best_epoch,
                                  train_people=len(np.unique(people[tr])),test_people=len(np.unique(people[te])),
                                  n_epochs=len(te),**vals))
            print(f'fold {fold}/5 {name}: epochs={best_epoch}, accuracy={vals["accuracy"]:.4f}, '
                  f'macro-F1={vals["macro_f1"]:.4f}, N1-F1={vals["n1_f1"]:.4f}',flush=True)
            del tensor_final,scaled_final,model
            if DEVICE=='cuda':
                torch.cuda.empty_cache()
        oof_folds[te]=fold
        pd.DataFrame(fold_rows).to_csv(output_dir/'fold_metrics_partial.csv',index=False)
        n_done+=1
        if quick_test:
            break
    pd.DataFrame(fold_rows).to_csv(output_dir/'fold_metrics.csv',index=False)
    pd.DataFrame(hist_rows).to_csv(output_dir/'inner_validation_history.csv',index=False)
    if quick_test:
        (output_dir/'TEST_ONLY.txt').write_text('One-fold smoke test. These are not five-fold results.\n')
        return
    if not all((v>=0).all() for v in out.values()):
        raise RuntimeError('Incomplete out-of-fold predictions')
    rf_pred={'RF_current':np.array([STAGES.index(x) for x in rf_current]),
             'RF_previous_two':np.array([STAGES.index(x) for x in rf_context])}
    all_pred={**rf_pred,**out}
    summary=[];pp=[]
    for name,pred in all_pred.items():
        for prot in ['ALL','SC','ST']:
            mask=np.ones(len(y),dtype=bool) if prot=='ALL' else np.char.startswith(recordings,prot)
            summary.append(dict(method=name,protocol=prot,n_epochs=int(mask.sum()),
                                people=len(np.unique(people[mask])),**score(y[mask],pred[mask])))
        pd.DataFrame(confusion_matrix(y,pred,labels=list(range(5))),
                     index=STAGES,columns=STAGES).to_csv(output_dir/f'confusion_{name}.csv')
        for person in np.unique(people):
            mask=people==person
            pp.append(dict(person=person,method=name,protocol=person[:2],n_epochs=int(mask.sum()),**score(y[mask],pred[mask])))
    pd.DataFrame(summary).to_csv(output_dir/'summary.csv',index=False)
    pp=pd.DataFrame(pp);pp.to_csv(output_dir/'participant_metrics.csv',index=False)
    target=['LSTM_current','LSTM_previous_two']
    comparisons=[]
    rng=np.random.default_rng(SEED)
    piv=pp.pivot(index='person',columns='method',values=['accuracy','macro_f1','n1_precision','n1_recall','n1_f1'])
    for new,base in [('LSTM_previous_two','RF_previous_two'),('LSTM_current','RF_current'),('LSTM_previous_two','LSTM_current')]:
        for metric in ['accuracy','macro_f1','n1_f1','n1_precision','n1_recall']:
            diff=(piv[(metric,new)]-piv[(metric,base)]).to_numpy()
            boot=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
            comparisons.append(dict(comparison=f'{new}_minus_{base}',metric=metric,
                                    mean_participant_difference=float(diff.mean()),
                                    ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975)),
                                    people_better=int((diff>0).sum()),people_worse=int((diff<0).sum())))
    pd.DataFrame(comparisons).to_csv(output_dir/'paired_participant_bootstrap.csv',index=False)
    np.savez_compressed(output_dir/'heldout_predictions.npz',y=np.array(STAGES)[y],people=people,recordings=recordings,
                        fold=oof_folds,**{k:np.array(STAGES)[v] for k,v in all_pred.items()})
    (output_dir/'configuration.json').write_text(json.dumps(dict(stages=STAGES,seed=SEED,device=DEVICE,
        max_epochs=MAX_EPOCHS,patience=PATIENCE,batch_size=BATCH_SIZE,hidden_size=HIDDEN_SIZE,
        torch_version=torch.__version__,numpy_version=np.__version__,
        inner_selection='participant-disjoint; macro-F1; selected epoch only',
        outer_refit='all outer training participants; fixed selected epoch count',
        historical_lstm_replication=False,source='same 22 engineered features, not raw PSG'),indent=2))
    print(pd.DataFrame(summary).to_string(index=False))
