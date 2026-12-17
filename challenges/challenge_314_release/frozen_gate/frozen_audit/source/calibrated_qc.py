"""Threshold-calibrated follow-up experiment. Independent synthetic calibration/test scenes."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from novelty_qc import scene,observe,train_reference,write_csv

ARMS=('random_confirm','novelty_only','qc_active')
NOISE=(.03,.08,.16)

def scored(first,second,det,noise,sel,method):
    raw,qc,rough,sm=det.scores(first,noise);raw2,qc2,rough2,sm2=det.scores(second,noise)
    if method=='novelty_only':return np.minimum(raw[sel],raw2)
    agree=np.sum(sm[sel]*sm2,axis=1)/(np.linalg.norm(sm[sel],axis=1)*np.linalg.norm(sm2,axis=1)+1e-12)
    return np.minimum(qc[sel],qc2)*np.clip(agree,0,1)/(1+10*np.maximum(rough[sel],rough2))

def pick(first,det,noise,method,rng,k):
    raw,qc,rough,_=det.scores(first,noise)
    if method=='random_confirm':return rng.choice(len(first),k,replace=False)
    return np.argsort(raw if method=='novelty_only' else qc)[-k:]

def make_rows(cube,t,b,noise,seed,det,scout=128,k=48):
    rng=np.random.default_rng(seed+100000);ids=rng.choice(t.size,scout,replace=False)
    first=np.array([observe(cube,i,noise,seed,0) for i in ids]);rows=[]
    for method in ARMS:
        sel=pick(first,det,noise,method,rng,k);second=np.array([observe(cube,ids[i],noise,seed,1) for i in sel]);s=np.full(scout,-np.inf);s[sel]=scored(first,second,det,noise,sel,method)
        rows.append((method,s,t.ravel()[ids],b.ravel()[ids],int(t.sum())))
    return rows

def threshold(scores,labels,target=.02):
    # Calibrate an upper-tail cutoff on all negatives (including unconfirmed), not on test data.
    neg=np.sort(scores[~labels]); rank=max(0,min(len(neg)-1,int(np.ceil((1-target)*len(neg)))-1));return float(np.nextafter(max(0.,neg[rank]),np.inf))

def stats(s,y,b,total,cut):
    pred=s>=cut;tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=int((~pred&y).sum());tn=int((~pred&~y).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,artifact_fp=int((pred&b).sum()),novelty_total=total)

def aggregate(rows):
    out=[]
    for n in sorted(set(x['noise'] for x in rows)):
        for m in ARMS:
            rs=[r for r in rows if r['noise']==n and r['method']==m];d={k:sum(r[k] for r in rs) for k in ['tp','fp','fn','tn','artifact_fp','novelty_total']};tp,fp,fn,tn=[d[k] for k in ('tp','fp','fn','tn')]
            out.append(dict(noise=n,method=m,runs=len(rs),**d,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),fpr=fp/max(1,fp+tn),scene_recall=tp/max(1,d['novelty_total'])))
    return out

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);det=train_reference();cal={};test=[];rngsets={'reference':list(range(6)),'calibration':list(range(40,60)),'test':list(range(200,230))}
    for seed in rngsets['calibration']:
        c,t,b=scene(seed)
        for n in NOISE:
            for m,s,y,art,total in make_rows(c,t,b,n,seed,det):cal.setdefault((n,m),[]).append((s,y))
    cuts={key:threshold(np.concatenate([z[0] for z in arr]),np.concatenate([z[1] for z in arr])) for key,arr in cal.items()}
    for seed in rngsets['test']:
        c,t,b=scene(seed)
        for n in NOISE:
            for m,s,y,art,total in make_rows(c,t,b,n,seed,det):test.append(dict(seed=seed,noise=n,method=m,reads=176,threshold=cuts[(n,m)],**stats(s,y,art,total,cuts[(n,m)])))
    write_csv(out/'trials.csv',test);summary=aggregate(test);write_csv(out/'summary.csv',summary)
    (out/'protocol.json').write_text(json.dumps(dict(scope='synthetic, same simulator family as exploratory test, fresh seeds; no physical validation',seeds=rngsets,calibration_target_fpr=.02,thresholds={f'{n}/{m}':v for (n,m),v in cuts.items()},scout=128,repeat=48,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('novelty_qc.py')]}),indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='calibrated_results');run(p.parse_args().out)
