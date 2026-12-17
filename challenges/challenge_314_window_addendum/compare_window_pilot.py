"""Paired candidate benchmark; 176 evaluation reads/arm, shared calibration/reference overhead."""
import argparse, hashlib, importlib.metadata, json, subprocess, sys, time
from pathlib import Path
import numpy as np
from novelty_qc import Detector,write_csv
from calibrated_qc import pick,scored,threshold,stats
from mexpsimu_replay import Replay,inject,labels_for
from validate_spatial import ArrayReplay,pseudo_scene,summarize
from window_qc_pilot import WindowQC
NOISE=(.03,.08,.16)
ARMS=('qc_active','qc_window')
SCENARIOS=('narrow','broad','ambiguous')

def hysteresis_mock(seed):
    # Spatially varying switching curves with multiple cycles and nonlinear branch asymmetry.
    # NOT a calibrated ferroelectric model or actual instrument data.
    rng=np.random.default_rng(seed); y,x=np.mgrid[:40,:40];t=np.linspace(0,6,192,endpoint=False);v=2*np.abs((t%2)-1)-1; direction=np.where(t%2<1,-1,1)
    offset=.4*np.sin(x/7)+.2*np.cos(y/9); coercive=.18+.12*np.sin((y+x)/10); amp=.7+.4*np.cos((y-x)/9); width=.08+.025*np.cos(x/6)
    c=amp[...,None]*np.tanh((v[None,None,:]-direction*coercive[...,None]-offset[...,None])/width[...,None]);c+=.2*v+.2*np.sin(x/6)[...,None];c+=.1*np.sin(2*np.pi*t+rng.uniform(0,6));return c

def block(r,ids,lab,seed,noise,scale,base,new,scenario):
    def read(j,rep):
        label=int(lab[j]); label=1 if scenario=='ambiguous' and label==2 else label
        return inject(r.read(ids[j]),label,seed,int(ids[j]),rep,noise,scale,scenario=='broad')
    a=np.array([read(j,0) for j in range(len(ids))]); rng=np.random.default_rng(seed+100000)
    for m in ARMS:
        sel=pick(a,base,noise,m,rng,48) if m=='qc_active' else np.argsort(new.first_score(a),kind='stable')[-48:]
        b=np.array([read(j,1) for j in sel]);s=np.full(len(ids),-np.inf)
        s[sel]=scored(a,b,base,noise,sel,m) if m=='qc_active' else new.confirm(a[sel],b)
        yield m,s,lab==1,lab==2

def run_seed(r,seed,preset):
    n=int(np.prod(r.shape));k=min(4,(n-256)//128)
    if k<1:raise ValueError('need >=384 positions')
    ids=np.random.default_rng(seed).permutation(n); ref=np.array([r.read(i) for i in ids[:128]]);scale=float(np.sqrt(np.mean(ref**2)))
    if not np.isfinite(scale) or scale<=0:raise ValueError('invalid scale')
    ref=ref/scale;base=Detector().fit(ref);rows=[];cids=ids[128:128+128*k].reshape(k,128);tids=ids[128+128*k:256+128*k]
    for ni,noise in enumerate(NOISE):
        new=WindowQC().fit(ref,noise);cal={m:[] for m in ARMS}
        for j,ii in enumerate(cids):
            s=seed*100+ni*10+j;lab=labels_for(s,128)
            for m,sc,y,b in block(r,ii,lab,s,noise,scale,base,new,'narrow'):cal[m].append((sc,y))
        cuts={m:threshold(np.concatenate([z[0] for z in v]),np.concatenate([z[1] for z in v])) for m,v in cal.items()}
        s=seed*100+ni*10+9;lab=labels_for(s,128)
        for scenario in SCENARIOS:
            for m,sc,y,b in block(r,tids,lab,s,noise,scale,base,new,scenario):
                rows.append(dict(preset=preset,seed=seed,noise=noise,scenario=scenario,method=m,reads=176,reference_reads=128,cal_blocks=k,threshold=cuts[m],**stats(sc,y,b,int(y.sum()),cuts[m])))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['mock','mexpsimu','eels'],required=True);p.add_argument('--root',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=list(range(1400,1410)));a=p.parse_args()
    if min(a.seeds)<1400 or len(set(a.seeds))!=len(a.seeds):p.error('distinct fresh seeds >=1400')
    a.out.mkdir(parents=True,exist_ok=False);rows=[];calls={};metadata={};start=time.time()
    if a.mode=='mock':
        factories={'smooth_mock':lambda s:ArrayReplay(pseudo_scene(s)), 'hysteresis_mock':lambda s:ArrayReplay(hysteresis_mock(s))}
    elif a.mode=='mexpsimu':
        import mexpsimu
        factories={n:(lambda s,n=n:Replay(mexpsimu.Microscope(n))) for n in ('PTO_BEPS_1d3um','PTO_BEPS_1d7um','PTO_BEPS_3um','artificial_defect_cAFM')};metadata['mexpsimu_version']=importlib.metadata.version('mexpsimu')
        if metadata['mexpsimu_version']!='0.1.1':raise ValueError('use frozen version 0.1.1')
    else:
        if a.root is None:p.error('--root required for EELS')
        root=a.root.resolve();sys.path.insert(0,str(root/'src'));from dm4_reader import load_spectrum_image
        metadata['base_commit']=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip();metadata['dm4_reader_sha256']=hashlib.sha256((root/'src'/'dm4_reader.py').read_bytes()).hexdigest();factories={}
        for i in ('936','945','964','1385','1422'):
            files=list((root/'data').glob('*/id'+i+'_*.dm4'))
            if len(files)!=1:raise ValueError('need exactly one DM4 for '+i)
            cube=np.asarray(load_spectrum_image(files[0])['cube'],float);binned=np.stack([cube[...,k].mean(-1) for k in np.array_split(np.arange(cube.shape[-1]),128)],axis=-1)
            if not np.isfinite(binned).all():raise ValueError('nonfinite data')
            metadata[i]={'sha256':hashlib.sha256(files[0].read_bytes()).hexdigest(),'shape':list(cube.shape)};factories['eels_'+i]=(lambda s,c=binned:ArrayReplay(c))
    for name,factory in factories.items():
        for seed in a.seeds:
            r=factory(seed);rows+=run_seed(r,seed,name);calls[name]=calls.get(name,0)+r.calls;print(name,seed,'PASS',r.calls,flush=True)
    write_csv(a.out/'trials.csv',rows);write_csv(a.out/'summary.csv',summarize(rows));root=Path(__file__).resolve().parent
    (a.out/'protocol.json').write_text(json.dumps(dict(scope='mock or recorded backgrounds with injected perturbations, not physical novelty labels',mode=a.mode,seeds=a.seeds,noise=NOISE,scenarios=SCENARIOS,arms=ARMS,scout=128,repeat=48,reference=128,cal_blocks='up to 4x128 disjoint positions',threshold_target_fpr=.02,calls=calls,metadata=metadata,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.py'))},seconds=time.time()-start),indent=2));print('COMPLETE',len(rows),'arm-runs',sum(calls.values()),'reads')
if __name__=='__main__':main()
