"""Audit paired comparisons and summarize without tuning on the test set."""
import argparse, csv, hashlib, json
from pathlib import Path
import pandas as pd

def audit(path,source):
    p=Path(path); protocol=json.loads((p/'protocol.json').read_text());d=pd.read_csv(p/'trials.csv');keys=['preset','seed','noise','scenario','method'];counts=['tp','fp','fn','tn','artifact_fp','novelty_total']
    assert not d.duplicated(keys).any() and (d[counts]>=0).all().all()
    assert set(d.method)=={'qc_active','qc_window'} and set(d.noise)=={.03,.08,.16} and set(d.scenario)=={'narrow','broad','ambiguous'}
    assert set(d.seed)==set(protocol['seeds']) and len(d)==len(d.preset.unique())*len(protocol['seeds'])*18
    assert (d.reads==176).all() and (d.reference_reads==128).all() and (d[['tp','fp','fn','tn']].sum(axis=1)==128).all()
    assert (d.tp+d.fn==d.novelty_total).all() and (d.artifact_fp<=d.fp).all() and (d.artifact_fp<=d.novelty_total).all()
    assert (d.groupby(keys[:-1]).size()==2).all()
    for name,h in protocol['source_sha256'].items():assert hashlib.sha256((Path(source)/name).read_bytes()).hexdigest()==h,name
    # Independently aggregate, including each dataset and all dataset/seed repeats (not independent specimens).
    out=[]
    for dataset,z in [('ALL',d)]+list(d.groupby('preset')):
        for (scenario,m),g in z.groupby(['scenario','method']):
            t,f,n,tn,af,total=g[counts].sum();out.append(dict(preset=dataset,scenario=scenario,method=m,runs=len(g),tp=int(t),fp=int(f),fn=int(n),tn=int(tn),artifact_fp=int(af),novelty_total=int(total),f1=2*t/max(1,2*t+f+n),precision=t/max(1,t+f),recall=t/max(1,t+n),fpr=f/max(1,f+tn),artifact_accept_rate=af/max(1,total)))
    results=pd.DataFrame(out);print('PASS',p,len(d),'arm-runs;',len(protocol['source_sha256']),'source hashes');print(results.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    return results
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--source',default=str(Path(__file__).resolve().parent));a=p.parse_args()
    for path in a.paths:audit(path,a.source)
