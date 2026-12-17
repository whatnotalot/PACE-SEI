"""Paired replay audit. Original arms vs frozen v2. Synthetic labels only.
Per-seed disjoint ref/cal/test locations, calibration reused across noise conditions.
The ambiguous stress case injects exactly the same distribution in novelty and artifact labels.
"""
import argparse, hashlib, json, time, importlib.metadata
from pathlib import Path
import numpy as np
from novelty_qc import Detector, scene, write_csv
from calibrated_qc import pick, scored, threshold, stats
from mexpsimu_replay import Replay, inject, labels_for
from qc_v2 import RobustQC
from spatial_qc import SpatialQC
ARMS=('random_confirm','novelty_only','qc_active','qc_v2','qc_spatial')
NOISE=(.03,.08,.16)
class ArrayReplay:
    def __init__(self,cube): self.shape=cube.shape[:2];self.cube=cube.reshape(-1,cube.shape[-1]);self.calls=0
    def read(self,i): self.calls+=1;return self.cube[int(i)].copy()

def pseudo_scene(seed):
    # Heterogeneous background with varying widths/centers, offsets, slopes, correlated local changes.
    # No class-specific signals until injection; not actual microscope data.
    r=np.random.default_rng(seed); x=np.linspace(0,1,128); y,z=np.mgrid[:40,:40]; a=np.zeros((40,40,128))
    for i in range(4):
        c=r.uniform(.12,.88)+.035*np.sin(y/5+r.uniform(0,6))+.02*np.cos(z/7+r.uniform(0,6))
        w=r.uniform(.045,.13);amp=r.uniform(.3,1.2)*(1+.35*np.cos((y+z)/8+r.uniform(0,6)))
        a+=amp[...,None]*np.exp(-.5*((x-c[...,None])/w)**2)
    a+=.4+.25*np.sin(z/9)[...,None]+.25*np.cos(y/6)[...,None]*(x-.5)
    return a

def block(r,ids,labels,seed,noise,scale,old,new,spatial,scenario='narrow'):
    # Independent injected read noise and exactly matched draws across arms. Native replay deterministic.
    def get(j,rep):
        lab=int(labels[j]); actual=1 if scenario=='ambiguous' and lab==2 else lab
        return inject(r.read(ids[j]),actual,seed,int(ids[j]),rep,noise,scale,scenario=='broad')
    first=np.array([get(j,0) for j in range(len(ids))]);rng=np.random.default_rng(seed+100000)
    for m in ARMS:
        sel=np.argsort(spatial.first_score(first,ids))[-48:] if m=='qc_spatial' else (np.argsort(new.first_score(first))[-48:] if m=='qc_v2' else pick(first,old,noise,m,rng,48))
        second=np.array([get(j,1) for j in sel]); s=np.full(len(ids),-np.inf)
        s[sel]=spatial.confirm(first[sel],second,ids[sel]) if m=='qc_spatial' else (new.confirm(first[sel],second) if m=='qc_v2' else scored(first,second,old,noise,sel,m))
        yield m,s,labels==1,labels==2

def run_seed(r,seed,preset):
    n=int(np.prod(r.shape)); k=min(4,(n-256)//128)
    if k<1:raise ValueError(f'{preset}: need >=384 spatial locations, got {n}')
    ids=np.random.default_rng(seed).permutation(n); ref=np.array([r.read(i) for i in ids[:128]]);scale=float(np.sqrt(np.mean(ref**2)))
    if not np.isfinite(scale) or scale<=0:raise ValueError('invalid scale')
    ref=ref/scale; old=Detector().fit(ref); rows=[]; cids=ids[128:128+128*k].reshape(k,128);tids=ids[128+128*k:256+128*k]
    for ni,noise in enumerate(NOISE):
        new=RobustQC().fit(ref,noise); spatial=SpatialQC().fit(ref,ids[:128],r.shape,noise); cal={m:[] for m in ARMS}
        for j,ii in enumerate(cids):
            s=seed*100+ni*10+j;labels=labels_for(s,128)
            for m,sc,y,b in block(r,ii,labels,s,noise,scale,old,new,spatial):cal[m].append((sc,y))
        cuts={m:threshold(np.concatenate([z[0] for z in v]),np.concatenate([z[1] for z in v])) for m,v in cal.items()}
        s=seed*100+ni*10+9; labels=labels_for(s,128)
        for scenario in ('narrow','broad','ambiguous'):
            for m,sc,y,b in block(r,tids,labels,s,noise,scale,old,new,spatial,scenario):
                rows.append(dict(preset=preset,seed=seed,noise=noise,scenario=scenario,method=m,reads=176,reference_reads=128,cal_blocks=k,threshold=cuts[m],**stats(sc,y,b,int(y.sum()),cuts[m])))
    return rows

def summarize(rows):
    out=[]
    for key in sorted({(r['preset'],r['noise'],r['scenario'],r['method']) for r in rows}):
        rs=[r for r in rows if tuple(r[k] for k in ('preset','noise','scenario','method'))==key];d={k:sum(r[k] for r in rs) for k in ('tp','fp','fn','tn','artifact_fp','novelty_total')};t,f,n,z=(d[k] for k in ('tp','fp','fn','tn'))
        out.append(dict(zip(('preset','noise','scenario','method'),key),runs=len(rs),**d,precision=t/max(1,t+f),recall=t/max(1,t+n),f1=2*t/max(1,2*t+f+n),fpr=f/max(1,f+z),artifact_accept_rate=d['artifact_fp']/max(1,d['novelty_total'])))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--synthetic',action='store_true');p.add_argument('--presets',nargs='+',default=['PTO_BEPS_1d3um','PTO_BEPS_1d7um','PTO_BEPS_3um','artificial_defect_cAFM']);p.add_argument('--seeds',nargs='+',type=int,default=list(range(920,930)));p.add_argument('--out',required=True);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<920: p.error('use distinct fresh seeds >=920')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False); rows=[]; calls={}; failures=[];start=time.time(); presets=['heterogeneous_mock'] if a.synthetic else a.presets
    if not a.synthetic:import mexpsimu
    for preset in presets:
        try:
            for seed in a.seeds:
                r=ArrayReplay(pseudo_scene(seed)) if a.synthetic else Replay(mexpsimu.Microscope(preset));rows+=run_seed(r,seed,preset);calls[preset]=calls.get(preset,0)+r.calls
                print(preset,seed,'PASS',r.calls,flush=True)
        except Exception as e:
            failures.append(dict(preset=preset,error=repr(e)));print(preset,'ERROR',repr(e),flush=True)
    if not rows: raise SystemExit('No successful replay')
    write_csv(out/'trials.csv',rows); summary=summarize(rows);write_csv(out/'summary.csv',summary)
    files=['spatial_qc.py','qc_v2.py','validate_spatial.py','novelty_qc.py','calibrated_qc.py','mexpsimu_replay.py'];root=Path(__file__).resolve().parent
    (out/'protocol.json').write_text(json.dumps(dict(scope='heterogeneous mock spectra' if a.synthetic else 'mexpsimu recorded background with synthetic perturbations, not physical labels',base_commit='0bf5025e5dbd7c2f0ca4aca169ef03de4acfe166',seeds=a.seeds,noise=list(NOISE),calls=calls,failures=failures,reference_per_seed=128,calibration_blocks='up to 4 x 128, spatially disjoint within seed',scout=128,repeat=48,threshold_target_fpr=.02,scenarios='narrow, broad shifted artifact, ambiguous identical injection distributions; stress cases share test positions; across seeds same recorded specimen can overlap',mexpsimu_version=None if a.synthetic else importlib.metadata.version('mexpsimu'),source_sha256={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files},seconds=time.time()-start),indent=2))
    print('COMPLETE',len(rows),'arm-runs',sum(calls.values()),'replay calls; failures=',failures)
    if failures:raise SystemExit(2)
if __name__=='__main__':main()
