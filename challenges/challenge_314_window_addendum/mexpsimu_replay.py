"""Recorded mexpsimu AFM replay with CONTROLLED synthetic perturbations (not physical labels).
Read budget: reference + calibration overhead reported; all arms get same scout and repeat count.
Do not run against hardware. The PyPI API uses (col,row) pixels; verified position each read.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from novelty_qc import Detector,write_csv
from calibrated_qc import ARMS, pick, scored, threshold, stats, aggregate

class Replay:
    def __init__(self,scope):
        self.scope=scope; self.shape=tuple(scope.dataset.measurement_shape);self.calls=0;self.axis=None
        if len(self.shape)!=2:raise ValueError('expected two-dimensional spectroscopy grid')
    def read(self,idx):
        row,col=np.unravel_index(int(idx),self.shape)
        axis,y=self.scope.spectroscopy(int(col),int(row),units='px');self.calls+=1
        if (self.scope.position.row,self.scope.position.col)!=(row,col):raise RuntimeError('coordinate mismatch')
        axis=np.asarray(axis,float);y=np.asarray(y,float)
        if y.ndim!=1 or axis.shape!=y.shape or not np.isfinite(y).all() or not np.isfinite(axis).all():raise ValueError('invalid spectrum')
        if self.axis is None:self.axis=axis.copy()
        elif not np.array_equal(self.axis,axis):raise ValueError('spectral axis changed')
        return y

def inject(y,label,seed,idx,rep,noise,scale,broad_artifact=False):
    """Labels denote injected changes only, not scientific truth of recorded spectra."""
    y=y/scale; x=np.linspace(0,1,len(y));p=np.random.default_rng(np.random.SeedSequence([seed,int(idx),999]));r=np.random.default_rng(np.random.SeedSequence([seed,int(idx),rep]));
    if label==1:y=y+p.uniform(.18,.36)*np.exp(-.5*((x-p.uniform(.42,.58))/p.uniform(.035,.065))**2)
    if label==2:
        if broad_artifact:y=y+.3*np.exp(-.5*((x-.5)/.055)**2)
        else:y=y+.5*np.exp(-.5*((x-.88)/.009)**2)
    y=y+r.normal(0,noise,len(y))
    if r.random()<.14:
        for k in r.choice(len(y),2,replace=False):y[k]+=r.choice([-1,1])*r.uniform(.6,1.5)
    return y

def one(replay,det,ids,labels,noise,seed,scale,k,broad_artifact=False):
    rng=np.random.default_rng(seed+100000)
    first=np.array([inject(replay.read(i),l,seed,i,0,noise,scale,broad_artifact) for i,l in zip(ids,labels)])
    for m in ARMS:
        sel=pick(first,det,noise,m,rng,k)
        second=np.array([inject(replay.read(ids[j]),labels[j],seed,ids[j],1,noise,scale,broad_artifact) for j in sel]);s=np.full(len(ids),-np.inf);s[sel]=scored(first,second,det,noise,sel,m)
        yield m,s,labels==1,labels==2

def labels_for(seed,n):
    r=np.random.default_rng(seed+899); l=np.zeros(n,int);order=r.permutation(n);l[order[:n//8]]=1;l[order[n//8:n//4]]=2;return l

def run(scope,out,preset,seed=400):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);r=Replay(scope);rng=np.random.default_rng(seed); N=np.prod(r.shape)
    if N<128+128*6:raise ValueError('need at least 896 distinct positions')
    ids=rng.permutation(N);ref_ids=ids[:128]; raw=np.array([r.read(i) for i in ref_ids]);scale=float(np.sqrt(np.mean(raw**2)))
    if not np.isfinite(scale) or scale<=0:raise ValueError('invalid reference scale')
    det=Detector().fit(raw/scale);cal={};rows=[];noise_levels=[.03,.08,.16];k=48
    # Each noise condition has a different calibration block and test block. No pixel overlap.
    for j,n in enumerate(noise_levels):
        cids=ids[128+128*j:128+128*(j+1)];tids=ids[128+128*(j+3):128+128*(j+4)];cl=labels_for(seed+j+1,128);tl=labels_for(seed+j+101,128)
        for m,s,y,b in one(r,det,cids,cl,n,seed+j+1,scale,k):cal[(n,m)]=threshold(s,y)
        for m,s,y,b in one(r,det,tids,tl,n,seed+j+101,scale,k):rows.append(dict(noise=n,method=m,reads=176,threshold=cal[(n,m)],**stats(s,y,b,int(y.sum()),cal[(n,m)])))
        # Additional out-of-distribution broad-artifact test, same positions/noise, changed artifact model; not independent.
        for m,s,y,b in one(r,det,tids,tl,n,seed+j+101,scale,k,True):rows.append(dict(noise=n,method=m+'_broad_artifact_stress',reads=176,threshold=cal[(n,m)],**stats(s,y,b,int(y.sum()),cal[(n,m)])))
    write_csv(out/'trials.csv',rows);(out/'protocol.json').write_text(json.dumps(dict(scope='recorded replay with synthetic perturbation labels only; no physical ground truth; per-preset recalibration; no hardware control',preset=preset,shape=r.shape,seed=seed,reference_calls=128,physical_replay_api_calls=r.calls,shared_first_reads=True,logical_reads_per_arm=176,threshold_calibration='target 2% empirical FPR, small calibration block',scale_rms=scale,noise_units='fraction of reference RMS',positions_disjoint=True,voltage_source=getattr(scope,'voltage_source',None),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('calibrated_qc.py'),Path(__file__).with_name('novelty_qc.py')]}),indent=2));print(json.dumps(rows,indent=2));print('REPLAY COMPLETE',r.calls,'spectroscopy API calls')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preset',default='PTO_BEPS_1d3um');p.add_argument('--out',default='mex_results');p.add_argument('--seed',type=int,default=400);p.add_argument('--list',action='store_true');a=p.parse_args()
    import mexpsimu
    if a.list:print(mexpsimu.list_presets())
    else:run(mexpsimu.Microscope(a.preset),a.out,a.preset,a.seed)
