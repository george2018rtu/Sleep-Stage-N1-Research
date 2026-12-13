"""Sleep-EDF development endpoint audit. No feature extraction or model training.
Uses verified epoch IDs, the original annotation labeling rule, and the corrected
rule. Tries a validated EDF header-only download; falls back to a full temporary
PSG if HTTP range requests or header validation are unavailable.
"""
import csv
import hashlib
import io
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urljoin, urlparse, unquote
from html.parser import HTMLParser

import mne
import numpy as np
import requests

ROOT = Path.cwd()
DATA = ROOT / 'sleep_staging_combined_50people.npz'
VERIFIED = ROOT / 'n1_verified_temporal_results.zip'
OUT = ROOT / 'v19_duration_audit_results'
BASE = 'https://physionet.org/files/sleep-edfx/1.0.0/'
EXPECTED = {DATA.name: '158b97e56400548a060c0d629cb4b4405407d139a9b470de8c450823fdc2e2d2', VERIFIED.name: '9672ebdb2cfbd37f4fbfeac8c1efc96fa15e6b92081110411350b55957df2633'}
STAGE = {'Sleep stage W':0,'Sleep stage 1':1,'Sleep stage 2':2,'Sleep stage 3':3,'Sleep stage 4':3,'Sleep stage R':5,'Movement':6,' arousal':6,'UNKNOWN':9,'Sleep stage ?':9,'Artefact':9,'Lights off':9,'Lights on':9}
LABEL = {0:'W',1:'N1',2:'N2',3:'N3',5:'REM'}
SESSION = requests.Session()
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
SESSION.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429,500,502,503,504], allowed_methods=['GET'])))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.hrefs=[]
    def handle_starttag(self, tag, attrs):
        if tag=='a':
            self.hrefs.extend(v for k,v in attrs if k=='href' and v)


def directory(protocol):
    url = BASE + protocol + '/'
    r = SESSION.get(url, timeout=90); r.raise_for_status()
    p=Links(); p.feed(r.text)
    names={unquote(Path(urlparse(h).path).name) for h in p.hrefs}
    return url, names


def download(url, path):
    with SESSION.get(url, stream=True, timeout=(30,120)) as r:
        r.raise_for_status()
        with path.open('wb') as f:
            for chunk in r.iter_content(1024*1024):
                f.write(chunk)
    if not path.stat().st_size:
        raise RuntimeError('Empty download: '+url)


def validated_header(prefix, total):
    """Validate a plain EDF header and its declared data length."""
    if len(prefix)<256 or prefix[:8].strip()!=b'0':
        raise ValueError('Not a standard EDF header')
    h=int(prefix[184:192]); n=int(prefix[252:256]); records=int(prefix[236:244]); sec=float(prefix[244:252])
    if n<=0 or records<=0 or sec<=0 or h!=256+256*n or len(prefix)<h:
        raise ValueError('Incomplete or invalid EDF header')
    labels=[prefix[256+16*i:256+16*(i+1)].strip().lower() for i in range(n)]
    if prefix[192:236].strip().startswith(b'EDF+') or any(b'annotation' in lab for lab in labels):
        raise ValueError('EDF+ or embedded annotations: full file required')
    pos=256+216*n
    samples=[int(prefix[pos+8*i:pos+8*(i+1)]) for i in range(n)]
    if min(samples)<=0 or h+2*records*sum(samples)!=total:
        raise ValueError('EDF length does not match HTTP resource size')
    return prefix[:h], records, sec, max(samples)


def get_psg(url,path):
    # If the server responds with a full 200 body, save it directly, avoiding
    # a second download. For a valid plain EDF 206 response, a temporary file
    # holds the genuine header and the declared length only; no waveform is read.
    with SESSION.get(url, headers={'Range':'bytes=0-65535','Accept-Encoding':'identity'}, stream=True, timeout=(30,120)) as r:
        r.raise_for_status()
        if r.status_code==200:
            with path.open('wb') as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)
            return 'full_psg',None
        if r.status_code==206:
            try:
                match=re.fullmatch(r'bytes 0-(\d+)/(\d+)',r.headers.get('Content-Range',''))
                if not match: raise ValueError('Missing valid Content-Range')
                end,total=map(int,match.groups())
                if end>65535: raise ValueError('Unexpected range size')
                prefix=r.content
                if len(prefix)!=end+1: raise ValueError('Incomplete range body')
                header,records,sec,max_samples=validated_header(prefix,total)
                with path.open('wb') as f:
                    f.write(header); f.truncate(total)
                return 'validated_header_only',(records,sec,max_samples)
            except (ValueError,IndexError,OverflowError) as exc:
                print('  Range fallback:',exc,flush=True)
    download(url,path)
    return 'full_psg',None


def reconstruct(annotations, duration, num_epochs):
    # This is the original extractor's annotation logic, including integer
    # truncation, valid-code filtering, majority vote, and tie handling.
    vector=np.full(duration,9,dtype=np.int64)
    for onset, length, desc in zip(annotations.onset,annotations.duration,annotations.description):
        start=int(onset); end=int(onset+length)
        if start<duration:
            vector[start:min(end,duration)]=STAGE.get(desc,9)
    result={}
    for ep in range(num_epochs):
        chunk=vector[ep*30:(ep+1)*30]
        valid=chunk[np.isin(chunk,[0,1,2,3,5])]
        if len(valid): result[ep]=LABEL[int(np.bincount(valid).argmax())]
    return result


def compare(a,b,recording,kind):
    diffs=[]
    for ep in sorted(a.keys()|b.keys()):
        if a.get(ep)!=b.get(ep):
            diffs.append({'recording':recording,'comparison':kind,'epoch_index':ep,'before':a.get(ep,''),'after':b.get(ep,'')})
    return diffs


def write_csv(path, rows, fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def main():
    for p in (DATA,VERIFIED):
        if sha(p)!=EXPECTED[p.name]: raise RuntimeError('Unexpected input SHA-256: '+str(p))
    with np.load(DATA,allow_pickle=False) as d:
        y=d['y']; recordings=d['recordings']; people=d['participants']
    with zipfile.ZipFile(VERIFIED) as z:
        with np.load(io.BytesIO(z.read('verified_epoch_indices.npz')),allow_pickle=False) as d:
            assert np.array_equal(recordings,d['recordings']) and np.array_equal(people,d['participants'])
            indices=d['epoch_index']
    assert len(y)==len(indices)==110859 and len(np.unique(recordings))==51 and len(np.unique(people))==50
    assert len({(str(r),int(i)) for r,i in zip(recordings,indices)})==len(y)
    OUT.mkdir(exist_ok=True); checks=OUT/'per_recording'; checks.mkdir(exist_ok=True)
    receipt={'inputs':EXPECTED,'script_sha256':sha(Path(__file__)),'python':sys.version.split()[0],'numpy':np.__version__,'mne':mne.__version__,'requests':requests.__version__,'source':BASE,'purpose':'annotation endpoint audit only; no waveform or model validation'}
    rp=OUT/'run_receipt.json'
    if rp.exists() and json.loads(rp.read_text())!=receipt:
        raise RuntimeError('Receipt changed. Preserve or rename the existing output folder before rerunning.')
    atomic_json(rp,receipt)
    directories={p:directory(p) for p in ['sleep-cassette','sleep-telemetry']}
    results=[]; failures=[]; differences=[]
    for num,rec0 in enumerate(np.unique(recordings),1):
        rec=str(rec0); cp=checks/(rec+'.json')
        if cp.exists():
            saved=json.loads(cp.read_text()); results.append(saved['row']); differences.extend(saved['differences']); print(f'[{num}/51] {rec} checkpoint',flush=True); continue
        mask=recordings==rec0; archived={int(i):str(l) for i,l in zip(indices[mask],y[mask])}
        protocol='sleep-cassette' if rec.startswith('SC') else 'sleep-telemetry'
        url,names=directories[protocol]; psg=rec+'-PSG.edf'
        hyp=[n for n in names if n.endswith('-Hypnogram.edf') and n.split('-')[0][:-1]==rec[:-1]]
        print(f'[{num}/51] {rec}',flush=True)
        try:
            if psg not in names or len(hyp)!=1: raise RuntimeError(f'Unresolved recording pair: {psg}, {hyp}')
            with tempfile.TemporaryDirectory(prefix='sleep_endpoint_') as tmp:
                p=Path(tmp)/psg; h=Path(tmp)/hyp[0]
                download(urljoin(url,hyp[0]),h)
                hyp_sha=sha(h)
                mode,header=get_psg(urljoin(url,psg),p)
                raw=mne.io.read_raw_edf(p,preload=False,verbose='ERROR')
                try:
                    sf=float(raw.info['sfreq']); samples=int(raw.n_times)
                    if header is not None:
                        n,dur,ns=header
                        if samples!=n*ns or not np.isclose(sf,ns/dur,rtol=0,atol=1e-9):
                            raise RuntimeError('MNE sample count/rate differs from validated EDF header')
                    if not all(any(k in ch.upper() for ch in raw.ch_names) for k in ('EEG','EOG','EMG')):
                        raise RuntimeError('Original extraction channels missing')
                    # Same set_annotations operation as the source notebook;
                    # MNE aligns annotation origin and clips to recording bounds.
                    raw.set_annotations(mne.read_annotations(h))
                    old_duration=int(raw.times[-1]); new_duration=int(np.floor(samples/sf+1e-8))
                    num_epochs=samples//int(30*sf)
                    old=reconstruct(raw.annotations,old_duration,num_epochs)
                    new=reconstruct(raw.annotations,new_duration,num_epochs)
                finally:
                    raw.close()
            diffs=compare(archived,old,rec,'archive_vs_original_rule')+compare(old,new,rec,'original_vs_corrected_rule')
            row={'recording':rec,'participant':str(people[mask][0]),'psg_mode':mode,'hypnogram':hyp[0],'hypnogram_sha256':hyp_sha,'sfreq':sf,'n_times':samples,'complete_signal_epochs':num_epochs,'old_duration_s':old_duration,'corrected_duration_s':new_duration,'archived_retained':len(archived),'old_retained':len(old),'corrected_retained':len(new),'archive_vs_old_missing':len(archived.keys()-old.keys()),'archive_vs_old_extra':len(old.keys()-archived.keys()),'archive_vs_old_changed_labels':sum(archived[i]!=old[i] for i in archived.keys()&old.keys()),'added_epochs':len(new.keys()-old.keys()),'removed_epochs':len(old.keys()-new.keys()),'changed_labels':sum(old[i]!=new[i] for i in old.keys()&new.keys())}
            atomic_json(cp,{'row':row,'differences':diffs}); results.append(row); differences.extend(diffs)
            print(f"  {mode}; retained archive/old/new: {len(archived)}/{len(old)}/{len(new)}; differences: {len(diffs)}",flush=True)
        except Exception as exc:
            failures.append({'recording':rec,'error':repr(exc)}); print('  FAILED:',repr(exc),flush=True)
        atomic_json(OUT/'failures.json',failures)
    if results: write_csv(OUT/'recording_audit.csv',results,list(results[0]))
    write_csv(OUT/'epoch_differences.csv',differences,['recording','comparison','epoch_index','before','after'])
    counts={k:sum(r[k] for r in results) for k in ['archived_retained','old_retained','corrected_retained','archive_vs_old_missing','archive_vs_old_extra','archive_vs_old_changed_labels','added_epochs','removed_epochs','changed_labels']}
    complete=len(results)==51 and not failures
    summary={'recordings_expected':51,'recordings_completed':len(results),'recordings_failed':len(failures),'complete':complete,**counts,'original_rule_matches_archive':complete and counts['archived_retained']==110859 and not any(counts[k] for k in ['archive_vs_old_missing','archive_vs_old_extra','archive_vs_old_changed_labels']),'old_and_corrected_identical':complete and not any(counts[k] for k in ['added_epochs','removed_epochs','changed_labels']),'header_only_recordings':sum(r['psg_mode']=='validated_header_only' for r in results),'full_psg_recordings':sum(r['psg_mode']=='full_psg' for r in results)}
    summary['audit_pass']=summary['original_rule_matches_archive'] and summary['old_and_corrected_identical']
    atomic_json(OUT/'summary.json',summary); atomic_json(OUT/'failures.json',failures)
    print('\nFINAL AUDIT\n'+json.dumps(summary,indent=2),flush=True)
    print('Results:',OUT)
    if not complete: print('Rerun the same command to retry failed recordings.',flush=True); sys.exit(2)
    if not summary['audit_pass']: sys.exit(3)

if __name__=='__main__': main()
