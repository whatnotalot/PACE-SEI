"""Freeze development policy, then evaluate reserved DM4 sessions without tuning.
ID1422: reserved in user's reported development runs; team-wide exposure unknown.
ID1385: historically reported baseline, exploratory replication only.
Static replay, not live instrument or experimentally calibrated damage.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, platform, sys
from importlib.metadata import version
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import moha_training_finalize as t

ROOT=t.ROOT
SEEDS=(3,7,42,101,2026)
IDS=('936','945','964')
COV=(.1,.25,.4,.5,1.)
METHODS=('raw','PCA8')
FILES=('protocol.json','summary.csv','trials.csv','plans.csv','training_ranking.csv')
TRAIN=ROOT/'results/moha_validation/final_training'
RESERVED={1422:'id1422_cryo_Bisalt_SEI_CKedge_EELS_HL.dm4',1385:'id1385_cryo_4M_LiFSI_CKedge_EELS_HL.dm4'}

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_csv(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def jread(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write_json(p,data):Path(p).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
def now():return datetime.now(timezone.utc).isoformat()
def env():return {'python':platform.python_version(),**{x:version(x) for x in ('numpy','scipy','scikit-learn','rosettasciio')}}
def code_hashes():
    paths=[Path(__file__),Path(t.__file__),Path(t.ad.__file__),Path(t.eq.__file__),Path(t.ad.audit.__file__),Path(t.base.__file__),Path(t.physics.__file__)]
    return {p.resolve().relative_to(ROOT).as_posix():digest(p) for p in paths}
def key(r):return (str(r['dataset']),float(r['target_coverage']),r['reconstruction'])
def check(condition,msg):
    if not condition:raise RuntimeError(msg)

def rank_checked(summary,trials):
    expected={(i,f,m) for i in IDS for f in COV for m in METHODS}
    check(len(summary)==30 and {key(r) for r in summary}==expected,'Unexpected summary groups')
    check(len(trials)==150 and {(key(r),int(r['seed'])) for r in trials}=={(k,s) for k in expected for s in SEEDS},'Unexpected trial groups/seeds')
    for r in summary:
        group=[x for x in trials if key(x)==key(r)]
        check(len(group)==5,'Trial count mismatch')
        for metric in ('cube_relative_l2','map_nrmse'):
            vals=np.array([float(x[metric]) for x in group]); check(np.isfinite(vals).all() and (vals>=0).all(),'Invalid metrics')
            check(np.isclose(vals.mean(),float(r[metric+'_mean']),rtol=1e-10,atol=1e-12),'Trial-summary mismatch')
        check(all(x['feasible_under_scenario']==r['feasible_under_scenario'] for x in group),'Feasibility mismatch')
    ranking=[]
    for f in COV:
        for m in METHODS:
            rr=[r for r in summary if float(r['target_coverage'])==f and r['reconstruction']==m]
            ranking.append({'coverage':f,'reconstruction':m,'all_feasible':all(r['feasible_under_scenario']=='True' for r in rr),'mean_cube_l2':float(np.mean([float(r['cube_relative_l2_mean']) for r in rr]))})
    ranking.sort(key=lambda r:(not r['all_feasible'],r['mean_cube_l2']))
    check(ranking[0]['all_feasible'],'No feasible policy')
    return ranking

def freeze(path):
    check(not path.exists(),'Freeze already exists; do not overwrite it')
    p=jread(TRAIN/'protocol.json'); check(tuple(p['seeds'])==SEEDS and tuple(p['coverages'])==COV and p['pca_rank']==8,'Training protocol differs')
    check({str(s['dataset']) for s in p['sources']}==set(IDS),'Unexpected training sources')
    for s in p['sources']:check(digest(t.training_path(int(s['dataset'])))==s['sha256'],'Training source hash mismatch')
    current=code_hashes()
    for name,h in p['code_hashes'].items():check(any(Path(k).name==name and v==h for k,v in current.items()),f'Training code changed: {name}')
    ranking=rank_checked(read_csv(TRAIN/'summary.csv'),read_csv(TRAIN/'trials.csv'))
    check(ranking[0]['coverage']==1. and ranking[0]['reconstruction']=='PCA8','Winner differs from reviewed result; investigate without opening reserved data')
    manifest={'frozen_utc':now(),'scope':'static replay, not physical safety; gain calibrated from each full reference as simulator parameter; recorded spectrum is not pristine zero-dose truth', 'primary':ranking[0], 'training_ranking':ranking,'seeds':list(SEEDS),'coverages':list(COV),'methods':list(METHODS),'nominal_budget_fraction':.1,'pca_rank':8,'scenario':{'full_local_dose':100,'kV':200,'temperature_K':96.3,'max_ratio':.9,'assumed_nonoverlapping_disk':True},'primary_metric':'relative full-cube L2; equal session weighting during development','secondary_metrics':'all original metrics; no missing-edge imputation; local oxygen feature window exploratory','reserved_roles':{'1422':'reserved in reported personal development; team-wide prior access unknown','1385':'exploratory replication; previously reported by team'},'training_hashes':{f:digest(TRAIN/f) for f in FILES},'code_hashes':current,'environment':env()}
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:json.dump(manifest,f,indent=2,allow_nan=False)
    print('FROZEN',path,digest(path),manifest['primary'],flush=True)

def verify(path):
    m=jread(path)
    check(m['code_hashes']==code_hashes(),'Code changed since freeze')
    check(m['environment']==env(),'Environment changed since freeze')
    check(m['training_hashes']=={f:digest(TRAIN/f) for f in FILES},'Training artifacts changed since freeze')
    check(m['primary']['coverage']==1. and m['primary']['reconstruction']=='PCA8','Unexpected primary')
    check(tuple(m['seeds'])==SEEDS and tuple(m['coverages'])==COV and tuple(m['methods'])==METHODS,'Frozen choices changed')
    return m

def evaluate(path,id,out):
    m=verify(path); check(not out.exists(),'Output directory already exists; preserve prior attempt')
    held=(ROOT/'data/held_out').resolve(); src=(held/RESERVED[id]).resolve()
    check(src.parent==held and src.is_file(),'Expected reserved file missing or outside held_out')
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'run_start.json',{'freeze_sha256':digest(path),'role':m['reserved_roles'][str(id)],'dataset_sha256':digest(src),'start_utc':now()})
    ds=t.base.load_dm4_cube(src);gain=t.ad.gain_estimate(np.asarray(ds.cube,float),ds.energy_axis)
    rows,plans=t.evaluate(ds,str(id),gain,SEEDS,out);summary=t.summarize(rows)
    check(len(rows)==50 and len(summary)==10,'Incomplete evaluation')
    primary=next(r for r in summary if r['target_coverage']==1. and r['reconstruction']=='PCA8')
    check(primary['feasible_under_scenario'],'Primary is infeasible under specified scenario')
    t.ad.write_csv(out/'trials.csv',rows);t.ad.write_csv(out/'summary.csv',summary);t.ad.write_csv(out/'plans.csv',plans)
    write_json(out/'primary_result.json',{'freeze_sha256':digest(path),'dataset':id,'role':m['reserved_roles'][str(id)],'gain':gain,'shape':list(ds.cube.shape),'energy_range':[float(ds.energy_axis.min()),float(ds.energy_axis.max())],'primary':primary,'finished_utc':now()})
    print('PRIMARY',primary,flush=True);print('Saved',out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze',action='store_true');g.add_argument('--evaluate',type=int,choices=sorted(RESERVED));g.add_argument('--smoke',action='store_true')
    p.add_argument('--manifest',type=Path,default=ROOT/'results/moha_validation/frozen_policy.json');p.add_argument('--out-dir',type=Path)
    a=p.parse_args()
    if a.freeze:freeze(a.manifest.resolve())
    elif a.smoke:
        check(a.out_dir is not None and not a.out_dir.exists(),'Provide new smoke output directory');a.out_dir.mkdir(parents=True)
        _,cube,e=t.physics.generate_synthetic_sei_cube(ny=12,nx=12,seed=42);ds=t.base.CubeDataset('smoke','synthetic',cube,e,'eV')
        rows,plans=t.evaluate(ds,'synthetic',2.,(42,),a.out_dir);check(len(rows)==10,'Smoke row count');t.ad.write_csv(a.out_dir/'summary.csv',t.summarize(rows));print('PASS synthetic smoke; no reserved input')
    else:
        if a.out_dir is None:p.error('--out-dir required')
        evaluate(a.manifest.resolve(),a.evaluate,a.out_dir.resolve())
if __name__=='__main__':main()
