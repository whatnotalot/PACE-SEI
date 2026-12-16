"""Training-only matched-budget coverage/PCA benchmark and MCP selection parity audit.
No held-out input, no upstream edits, no cloud calls, no hardware control.
Run using the PACE-SEI venv. Synthetic smoke available with --synthetic.
"""
from __future__ import annotations
import argparse, asyncio, hashlib, json, os, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
import moha_adaptive_dwell as ad
import moha_equal_dose as eq
base, physics = eq.base, eq.physics
ROOT = Path(__file__).resolve().parents[1]
COVERAGES=(.10,.25,.40,.50,1.)
SEEDS=(3,7,42,101,2026)


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def training_path(id):
    train=(ROOT/'data/train').resolve()
    ps=list(train.glob(f'id{id}_*.dm4'))
    if len(ps)!=1 or ps[0].resolve().parent!=train:
        raise RuntimeError(f'Expected one training file for ID {id}')
    return ps[0].resolve()


def evaluate(ds, id, gain, seeds, out):
    cube=np.asarray(ds.cube,dtype=float); e=np.asarray(ds.energy_axis,dtype=float)
    if ds.energy_units.lower()!='ev' or not np.isfinite(cube).all(): raise ValueError('Invalid energy units or cube')
    ny,nx,nch=cube.shape; n=ny*nx; budget=round(.1*n)
    if budget<4: raise ValueError('Too few pixels')
    edges=ad.supported(e); rows=[]; plans=[]
    dc=min(physics.critical_dose_by_phase(200.,96.3).values())
    for f in COVERAGES:
        k=max(budget,round(f*n)); p=budget/k
        pts=base._make_uniform_grid(nx,ny,k) if k<n else [(x,y) for y in range(ny) for x in range(nx)]
        if len(pts)!=k or len(set(pts))!=k or abs(k*p-budget)>1e-8: raise AssertionError('Invalid plan')
        ids=[y*nx+x for x,y in pts]
        plan=dict(dataset=id,target_coverage=f,actual_coverage=k/n,samples=k,dwell=p,effective_dwell_units=budget,
                  assumed_full_local_dose=100.,modeled_max_ratio=100.*p/dc,feasible_under_scenario=100.*p/dc<=.9)
        plans.append(plan)
        for seed in seeds:
            obs=ad.acquire(cube.reshape(n,nch),ids,np.full(k,p),gain,seed,nx)
            for rank in (0,8):
                v=obs
                if rank:
                    model=PCA(n_components=min(rank,k-1,nch),svd_solver='randomized',random_state=seed)
                    v=np.maximum(model.inverse_transform(model.fit_transform(obs)),0.)
                rec=eq.reconstruct(pts,v,ny,nx)
                if rec.shape!=cube.shape or not np.isfinite(rec).all(): raise AssertionError('Invalid reconstruction')
                row={**plan,'seed':seed,'reconstruction':'raw' if not rank else 'PCA8',**ad.score(cube,rec,e,edges)}
                rows.append(row)
                print(f'{id} coverage={f:.2f} seed={seed} {row["reconstruction"]} cubeL2={row["cube_relative_l2"]:.6f} mapNRMSE={row["map_nrmse"]:.6f}',flush=True)
    return rows,plans


def summarize(rows):
    summary=[]
    for group in dict.fromkeys((r['dataset'],r['target_coverage'],r['reconstruction']) for r in rows):
        rr=[r for r in rows if (r['dataset'],r['target_coverage'],r['reconstruction'])==group]
        s={k:v for k,v in rr[0].items() if k in ('dataset','target_coverage','actual_coverage','samples','dwell','effective_dwell_units','assumed_full_local_dose','modeled_max_ratio','feasible_under_scenario','reconstruction')}
        s['seeds']=len(rr)
        for k in dict.fromkeys(k for r in rr for k in r):
            if k in s or k=='seed':continue
            v=[r[k] for r in rr if k in r and isinstance(r[k],(float,int)) and np.isfinite(r[k])]
            if v:
                s[k+'_mean']=float(np.mean(v));s[k+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else 0.;s[k+'_n']=len(v)
        summary.append(s)
    return summary


async def parity(out):
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport
    path=training_path(945);ds=base.load_dm4_cube(path);ny,nx,_=ds.cube.shape;n=ny*nx
    server=ROOT/'mcp/dtmicroscope-mcp/server.py'
    env={**os.environ,'DTMICROSCOPE_OUT':str(out/'mcp_artifacts')}
    transport=StdioTransport(command=sys.executable,args=[str(server)],env=env)
    records=[]
    async with Client(transport) as c:
        async def call(name, args):
            result=await c.call_tool(name,args)
            if getattr(result,'is_error',False):raise RuntimeError(str(result))
            return base._parse_mcp_result(result)
        for f in (.05,.10,.15,.25):
            k=round(f*n); coarse=base._make_uniform_grid(nx,ny,max(4,k//2))
            vals=[float(np.sum(ds.cube[y,x,:])) for x,y in coarse]
            await call('load_dataset',{'data_source':str(path),'dose_budget':k})
            b=await call('acquire_batch',{'points':[[x,y] for x,y in coarse]})
            coords=[(int(i['x']),int(i['y'])) for i in b['points']]
            if coords!=coarse:raise AssertionError('coarse coordinates mismatch')
            live=[float(i['integrated_intensity']) for i in b['points']]
            rounded=[round(v,6) for v in vals]
            rem=k-len(coarse)
            if int(b['dose_budget']['remaining'])!=rem:raise AssertionError('remaining budget mismatch')
            pick=lambda z:base._select_adaptive_from_coarse(nx,ny,coarse,z,rem)
            p0,pr,pm=pick(vals),pick(rounded),pick(live)
            if pm:await call('acquire_batch',{'points':[[x,y] for x,y in pm]})
            actual=await call('evaluate_reconstruction',{'method':'linear'})
            def score(p):
                pts=coarse+p;z=np.asarray([ds.cube[y,x,:] for x,y in pts]).sum(-1)
                return base._map_metrics(ds.cube.sum(-1),base._linear_reconstruct(pts,z,nx,ny))['nrmse']
            row=dict(budget=f,coarse_count=len(coarse),adaptive_count=rem,
                     max_intensity_difference=float(np.max(np.abs(np.array(vals)-live))),
                     max_rounded_intensity_difference=float(np.max(np.abs(np.array(rounded)-live))),
                     exact_selected_set_parity=set(p0)==set(pm),rounding_reproduces_live_set=set(pr)==set(pm),
                     offline_only=sorted(set(p0)-set(pm)),live_only=sorted(set(pm)-set(p0)),
                     offline_nrmse=score(p0),rounded_nrmse=score(pr),same_live_coordinates_offline_nrmse=score(pm),
                     actual_mcp_nrmse=actual['map_nrmse'],coarse_xy=coarse,offline_coarse_sums=vals,mcp_coarse_sums=live,
                     offline_adaptive_xy=p0,rounded_adaptive_xy=pr,live_adaptive_xy=pm)
            records.append(row)
            print({k:v for k,v in row.items() if k not in ('coarse_xy','offline_coarse_sums','mcp_coarse_sums','offline_adaptive_xy','rounded_adaptive_xy','live_adaptive_xy')},flush=True)
    (out/'selection_parity.json').write_text(json.dumps({'dataset_sha256':sha(path),'server_sha256':sha(server),'results':records},indent=2),encoding='utf8')


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--synthetic',action='store_true');g.add_argument('--training',action='store_true');g.add_argument('--parity',action='store_true')
    p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));p.add_argument('--out-dir',type=Path,required=True)
    a=p.parse_args();out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(s<0 for s in a.seeds) or len(set(a.seeds))!=len(a.seeds):p.error('Seeds must be distinct and nonnegative')
    if a.parity:asyncio.run(parity(out));return
    rows=[];plans=[];sources=[]
    if a.synthetic:
        _,cube,e=physics.generate_synthetic_sei_cube(seed=42); datasets=[('synthetic',base.CubeDataset('synthetic','synthetic',cube,e,'eV'),2.,None)]
    else:
        datasets=[]
        for id in (936,945,964):
            path=training_path(id); ds=base.load_dm4_cube(path)
            datasets.append((str(id),ds,ad.gain_estimate(np.asarray(ds.cube,float),ds.energy_axis),sha(path)))
    for id,ds,gain,digest in datasets:
        r,q=evaluate(ds,id,gain,a.seeds,out);rows+=r;plans+=q
        sources.append(dict(dataset=id,sha256=digest,shape=list(ds.cube.shape),gain=gain,energy_range=[float(ds.energy_axis.min()),float(ds.energy_axis.max())]))
    summary=summarize(rows)
    ad.write_csv(out/'trials.csv',rows);ad.write_csv(out/'summary.csv',summary);ad.write_csv(out/'plans.csv',plans)
    # Equal session weighting; compare only candidates feasible on every session in the illustrative scenario.
    ranking=[]
    for f in COVERAGES:
        for m in ('raw','PCA8'):
            rr=[r for r in summary if r['target_coverage']==f and r['reconstruction']==m]
            ranking.append(dict(target_coverage=f,reconstruction=m,sessions=len(rr),all_feasible=all(r['feasible_under_scenario'] for r in rr),mean_session_cube_relative_l2=float(np.mean([r['cube_relative_l2_mean'] for r in rr])),worst_session_cube_relative_l2=max(r['cube_relative_l2_mean'] for r in rr),mean_session_map_nrmse=float(np.mean([r['map_nrmse_mean'] for r in rr])),max_modeled_ratio=max(r['modeled_max_ratio'] for r in rr)))
    ranking.sort(key=lambda r:(not r['all_feasible'],r['mean_session_cube_relative_l2']))
    ad.write_csv(out/'training_ranking.csv',ranking)
    (out/'protocol.json').write_text(json.dumps(dict(scope='static replay; equal dwell units; feasibility separate, hypothetical 100 e-/A2 full dwell, 200kV, 96.3K, ratio cap .9; not hardware safety',sources=sources,coverages=COVERAGES,seeds=a.seeds,pca_rank=8,ranking_rule='feasible across all sessions first; then mean session relative full cube L2; other metrics reported separately',code_hashes={str(p.name):sha(p) for p in (Path(__file__),Path(ad.__file__),Path(eq.__file__),Path(base.__file__))}),indent=2),encoding='utf8')
    print('Saved',out,flush=True)

if __name__=='__main__':main()
