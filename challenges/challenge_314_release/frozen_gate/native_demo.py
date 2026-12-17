"""Native simulator replay, no injected labels. Candidate detection only.
All acquisitions through the public spectroscopy interface (or mock array for self-test).
The default no-control mode never declares physical novelty or artifact truth.
"""
import argparse,json,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
from novelty_qc import Detector,write_csv
from calibrated_qc import pick,scored,threshold
from corroboration import decisions
from mexpsimu_replay import Replay
from validate_spatial import ArrayReplay,pseudo_scene

def run(r,out,seed,preset):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(seed);n=int(np.prod(r.shape))
    if n<384:raise ValueError('need >=384 locations')
    ids=rng.permutation(n);log=[]
    def read(i,phase):
        y=np.asarray(r.read(int(i)),float);row,col=np.unravel_index(int(i),r.shape)
        if y.ndim!=1 or not np.isfinite(y).all():raise ValueError('bad spectrum')
        log.append(dict(step=len(log)+1,phase=phase,position=int(i),row=int(row),col=int(col)));return y
    ref=np.array([read(i,'reference') for i in ids[:128]]);scale=float(np.sqrt(np.mean(ref**2)))
    if not np.isfinite(scale) or scale<=0:raise ValueError('invalid reference scale')
    ref=ref/scale;repeated=np.array([read(i,'noise_check') for i in ids[:16]])/scale;diff=(repeated-ref[:16]).ravel();noise=float(1.4826*np.median(np.abs(diff-np.median(diff)))/np.sqrt(2));det=Detector().fit(ref)
    def block(indices,phase):
        first=np.array([read(i,phase+'_scout') for i in indices])/scale
        sel=pick(first,det,noise,'qc_active',rng,48);second=np.array([read(indices[j],phase+'_repeat') for j in sel])/scale
        s=np.full(128,-np.inf);s[sel]=scored(first,second,det,noise,sel,'qc_active')
        return first,sel,second,s
    _,_,_,scores=block(ids[128:256],'calibration');cut=threshold(scores,np.zeros(128,bool));first,sel,second,s=block(ids[256:384],'test');res=decisions(first[sel],second,None,det,noise,cut,0.,control_valid=False)
    mapping={int(j):d for j,d in zip(sel,res)};rows=[]
    for j,i in enumerate(ids[256:384]):
        row,col=np.unravel_index(int(i),r.shape);d=mapping.get(j)
        rows.append(dict(position=int(i),row=int(row),col=int(col),state=d.state if d else 'unconfirmed',reason=d.reason if d else 'no repeat acquired',pair_score=d.pair_score if d else '',requested_action='independent corroboration' if d and d.state=='unresolved' else 'none'))
    write_csv(out/'acquisitions.csv',log);write_csv(out/'decisions.csv',rows)
    states={s:sum(x['state']==s for x in rows) for s in sorted({x['state'] for x in rows})};assert len(log)==r.calls==496 and all(x['state']!='corroborated_candidate' for x in rows)
    info=dict(preset=preset,scope='native replay without labels; presumed nominal calibration may contain anomalies; deterministic repeatability is not real instrument noise',seed=seed,shape=list(r.shape),reads=r.calls,reference=128,noise_checks=16,calibration=176,evaluation=176,noise_estimate_normalized=noise,threshold=cut,states=states,source_sha256={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ['native_demo.py','corroboration.py','novelty_qc.py','calibrated_qc.py','mexpsimu_replay.py']})
    (out/'protocol.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preset',default='PTO_BEPS_1d3um');p.add_argument('--mock',action='store_true');p.add_argument('--seed',type=int,default=1200);p.add_argument('--out',required=True);a=p.parse_args()
    if a.mock:r=ArrayReplay(pseudo_scene(a.seed));preset='heterogeneous_mock'
    else:
        import mexpsimu
        r=Replay(mexpsimu.Microscope(a.preset));preset=a.preset
    run(r,a.out,a.seed,preset)
