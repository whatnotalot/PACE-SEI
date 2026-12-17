"""Matched synthetic-control experiment. Recorded replay optional, injection labels only.
All arms use 128 scouts, 48 targeted repeats, and 48 third reads (224).
Third read is unchanged or idealized selective control, NOT a real simulator setting.
"""
import argparse,hashlib,json,time,sys,subprocess
from pathlib import Path
import numpy as np
from novelty_qc import Detector,write_csv
from calibrated_qc import pick,scored,threshold,stats
from mexpsimu_replay import Replay,labels_for
from validate_spatial import ArrayReplay,pseudo_scene
from corroboration import contrast,decisions
NOISE=(.03,.08,.16)
SCENARIOS={'selective':(0.,1.,True),'partial':(.5,1.,False),'no_effect':(1.,1.,False),'confounded':(0.,.5,False)}
# Validity is a scenario-level external assumption, not inferred from the test labels.
def observe(y,lab,seed,idx,rep,noise,scale,artifact_gain=1.,novel_gain=1.):
    r=np.random.default_rng(np.random.SeedSequence([seed,int(idx),999]));x=np.linspace(0,1,len(y));feature=r.uniform(.18,.36)*np.exp(-.5*((x-r.uniform(.42,.58))/r.uniform(.035,.065))**2)
    out=np.asarray(y,float)/scale+(feature*(novel_gain if lab==1 else artifact_gain) if lab else 0.)
    rr=np.random.default_rng(np.random.SeedSequence([seed,int(idx),rep]));out=out+rr.normal(0,noise,len(y))
    if rr.random()<.14:
        for j in rr.choice(len(y),2,replace=False):out[j]+=rr.choice([-1,1])*rr.uniform(.6,1.5)
    return out

def get_block(r,ids,labels,s,noise,scale,det):
    a=np.array([observe(r.read(i),l,s,i,0,noise,scale) for i,l in zip(ids,labels)])
    sel=pick(a,det,noise,'qc_active',np.random.default_rng(s),48)
    b=np.array([observe(r.read(ids[j]),labels[j],s,ids[j],1,noise,scale) for j in sel]);pa=a[sel]
    ps=scored(pa,b,det,noise,np.arange(len(sel)),'qc_active');full=np.full(len(ids),-np.inf);full[sel]=ps
    return pa,b,sel,full

def run_seed(r,preset,seed):
    n=int(np.prod(r.shape));k=min(4,(n-256)//128)
    if k<1:raise ValueError('need >=384 locations')
    ids=np.random.default_rng(seed).permutation(n);raw=np.array([r.read(i) for i in ids[:128]]);scale=float(np.sqrt(np.mean(raw**2)))
    if not np.isfinite(scale) or scale<=0:raise ValueError('invalid scale')
    det=Detector().fit(raw/scale);cids=ids[128:128+128*k].reshape(k,128);tids=ids[128+128*k:256+128*k];rows=[]
    for ni,noise in enumerate(NOISE):
        scores=[];truth=[];deltas=[]
        for j,ii in enumerate(cids):
            s=seed*100+ni*10+j;lab=labels_for(s,128);a,b,sel,full=get_block(r,ii,lab,s,noise,scale,det)
            c=np.array([observe(r.read(ii[z]),lab[z],s,ii[z],2,noise,scale) for z in sel]);scores.append(full);truth.append(lab==1);deltas.extend(contrast(a,b,c))
        cut=threshold(np.concatenate(scores),np.concatenate(truth));dc=float(np.quantile(deltas,.95,method='higher'))
        s=seed*100+ni*10+9;lab=labels_for(s,128);a,b,sel,full=get_block(r,tids,lab,s,noise,scale,det)
        unchanged=np.array([observe(r.read(tids[z]),lab[z],s,tids[z],2,noise,scale) for z in sel]);q=scored(a,unchanged,det,noise,np.arange(len(sel)),'qc_active')
        repeat=np.full(128,-np.inf);repeat[sel]=np.minimum(full[sel],q)
        for scenario,(ag,ng,valid) in SCENARIOS.items():
            c=unchanged if scenario=='no_effect' else np.array([observe(r.read(tids[z]),lab[z],s,tids[z],2,noise,scale,ag,ng) for z in sel])
            for method in ('repeat_only','selective_gate'):
                pred=np.zeros(128,bool);unresolved=np.zeros(128,bool);sensitive=np.zeros(128,bool)
                if method=='repeat_only':pred=repeat>=cut
                else:
                    dec=decisions(a,b,c,det,noise,cut,dc,control_valid=valid)
                    for z,d in zip(sel,dec):
                        pred[z]=d.state=='corroborated_candidate';unresolved[z]=d.state=='unresolved';sensitive[z]=d.state=='control_sensitive'
                met=stats(pred.astype(float),lab==1,lab==2,int((lab==1).sum()),.5)
                rows.append(dict(preset=preset,seed=seed,noise=noise,scenario=scenario,method=method,reads=224,reference_reads=128,cal_blocks=k,pair_cut=cut,contrast_cut=dc,control_valid=valid,**met,unresolved=int(unresolved.sum()),control_sensitive=int(sensitive.sum()),unresolved_novelty=int((unresolved&(lab==1)).sum()),sensitive_novelty=int((sensitive&(lab==1)).sum())))
    return rows

def summarize(rows):
    out=[]
    for key in sorted({(r['preset'],r['noise'],r['scenario'],r['method']) for r in rows}):
        rs=[r for r in rows if tuple(r[k] for k in ('preset','noise','scenario','method'))==key];d={k:sum(r[k] for r in rs) for k in ('tp','fp','fn','tn','artifact_fp','novelty_total','unresolved','control_sensitive','unresolved_novelty','sensitive_novelty')};t,f,n,z=(d[k] for k in ('tp','fp','fn','tn'))
        out.append(dict(zip(('preset','noise','scenario','method'),key),runs=len(rs),**d,f1=2*t/max(1,2*t+f+n),precision=t/max(1,t+f),recall=t/max(1,t+n),fpr=f/max(1,f+z),artifact_accept=d['artifact_fp']/max(1,d['novelty_total'])))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['mock','mexpsimu','eels'],default='mock');p.add_argument('--root',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=list(range(1100,1110)));a=p.parse_args()
    if not a.seeds or min(a.seeds)<1100 or len(set(a.seeds))!=len(a.seeds):p.error('unique seeds >=1100')
    a.out.mkdir(parents=True,exist_ok=False);rows=[];calls={};meta={};start=time.time()
    if a.mode=='mock':presets=['heterogeneous_mock']
    elif a.mode=='mexpsimu':
        import mexpsimu,importlib.metadata
        presets=['PTO_BEPS_1d3um','PTO_BEPS_1d7um','PTO_BEPS_3um','artificial_defect_cAFM'];meta['mexpsimu_version']=importlib.metadata.version('mexpsimu')
    else:
        if a.root is None:p.error('--root required for eels')
        root=a.root.resolve();sys.path.insert(0,str(root/'src'));from dm4_reader import load_spectrum_image
        meta['commit']=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip();meta['dm4_reader_sha256']=hashlib.sha256((root/'src/dm4_reader.py').read_bytes()).hexdigest();presets=['936','945','964','1385','1422']
    for preset in presets:
        if a.mode=='eels':
            files=list((root/'data').glob('*/id'+preset+'_*.dm4'))
            if len(files)!=1:raise RuntimeError('expected exactly one DM4 '+preset)
            cube=np.asarray(load_spectrum_image(files[0])['cube'],float);meta[preset]={'sha256':hashlib.sha256(files[0].read_bytes()).hexdigest(),'shape':list(cube.shape)};cube=np.stack([cube[...,i].mean(-1) for i in np.array_split(np.arange(cube.shape[-1]),128)],axis=-1)
        for seed in a.seeds:
            r=ArrayReplay(pseudo_scene(seed)) if a.mode=='mock' else (Replay(mexpsimu.Microscope(preset)) if a.mode=='mexpsimu' else ArrayReplay(cube));rows+=run_seed(r,preset,seed);calls[preset]=calls.get(preset,0)+r.calls;print(preset,seed,'PASS',r.calls,flush=True)
    write_csv(a.out/'trials.csv',rows);write_csv(a.out/'summary.csv',summarize(rows));files=['validate_gate.py','corroboration.py','novelty_qc.py','calibrated_qc.py','mexpsimu_replay.py','validate_spatial.py','qc_v2.py','spatial_qc.py'];base=Path(__file__).resolve().parent
    (a.out/'protocol.json').write_text(json.dumps(dict(scope='mock or recorded background with artificial indistinguishable broad injection distributions; selective control is simulated, not simulator capability or physical truth',mode=a.mode,seeds=a.seeds,noise=NOISE,scenarios=SCENARIOS,logical_reads_per_arm=224,reference_reads=128,calibration='1 or 4 disjoint blocks of 224 per noise; target pair FPR .02, contrast quantile .95; no test fitting',calls=calls,metadata=meta,source_sha256={f:hashlib.sha256((base/f).read_bytes()).hexdigest() for f in files},seconds=time.time()-start),indent=2));print('COMPLETE',len(rows),'arm-runs')
if __name__=='__main__':main()
