"""Training-only PACE-SEI adaptive dwell allocation, static replay.
One acquisition per pixel. Pilot-only risk estimation, equal total nominal dwell,
conditional disk-probe fluence cap. Not a real hardware safety interlock.
Requires the previously supplied moha_equal_dose.py and moha_spectral_dose_audit.py.
"""
from __future__ import annotations
import argparse, csv, json, hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
import moha_equal_dose as eq
import moha_spectral_dose_audit as audit
base, physics = eq.base, eq.physics


def allocate(weights, total, floor, cap):
    """Bounded proportional allocation with exact budget via bisection."""
    w=np.asarray(weights,float)
    if not len(w) or np.any(~np.isfinite(w)) or np.any(w<=0): raise ValueError('Invalid weights')
    if total < len(w)*floor-1e-8 or total > len(w)*cap+1e-8: raise ValueError('Infeasible allocation')
    lo,hi=0.,cap/w.min()
    for _ in range(70):
        mid=(lo+hi)/2
        if np.clip(mid*w,floor,cap).sum()<total: lo=mid
        else: hi=mid
    p=np.clip((lo+hi)/2*w,floor,cap)
    if abs(p.sum()-total)>1e-7: raise AssertionError('Budget mismatch')
    return p


def gain_estimate(cube,e):
    # Mirrors team server estimator; full-reference simulator calibration, not policy input except scalar gain.
    region=cube[...,e<270] if e.max()>270 and (e<270).sum()>=16 else cube[...,:max(8,cube.shape[-1]//10)]
    m=region.mean(); v=np.var(np.diff(region,axis=-1))/2
    return float(np.clip(v/m,.05,500)) if np.isfinite(m) and m>1 and np.isfinite(v) and v>0 else 1.


def supported(e):
    return [name for name,w in physics.K_EDGE_WINDOWS.items() if all(e.min()<=v[0] and v[1]<=e.max() and ((e>=v[0])&(e<=v[1])).sum()>=4 for v in w.values())]


def acquire(flat, indices, dwells, gain, seed, nx):
    return np.asarray([eq.thin(flat[i],float(p),gain,np.random.default_rng(np.random.SeedSequence([seed,int(i)//nx,int(i)%nx])))/p for i,p in zip(indices,dwells)])


def pilot_weights(e, pilot, xy, idx, edges):
    # Relative shot-noise proxy for net edge integral: sqrt(raw count proxy)/net count.
    # Only acquired pilot spectra and spatial coordinates are available here.
    if edges:
        name='O_K' if 'O_K' in edges else edges[0]
        w=physics.K_EDGE_WINDOWS[name]; pre=(e>=w['pre'][0])&(e<=w['pre'][1]); post=(e>=w['post'][0])&(e<=w['post'][1])
        _,net=audit.edge_net(e,pilot,name)
        net_sum=net.sum(1); raw=pilot[:,post].sum(1)+pilot[:,pre].sum(1)*(post.sum()/pre.sum())**2
        denom=np.maximum(net_sum,max(float(np.median(net_sum))*.2,1.))
        risk=np.sqrt(np.maximum(raw,1.))/denom
    else:
        name='integrated_intensity_proxy'; risk=1./np.sqrt(np.maximum(pilot.sum(1),1.))
    risk=np.clip(risk,max(float(np.median(risk))*.25,1e-12),max(float(np.median(risk))*4,1e-12))
    dist=cdist(xy,xy[idx]); length=max(2.,np.sqrt(len(xy)/len(idx)))
    ker=np.exp(-.5*(dist/length)**2); pred=(ker@risk)/np.maximum(ker.sum(1),1e-15)
    return np.maximum(pred,1e-12),name


def score(cube, rec, e, edges):
    ny,nx,nch=cube.shape; t=cube.reshape(-1,nch); q=rec.reshape(-1,nch)
    m=base._map_metrics(cube.sum(-1),rec.sum(-1))
    row=dict(map_nrmse=m['nrmse'],map_pearson_r=m['pearson_r'],cube_relative_l2=float(np.linalg.norm(q-t)/max(np.linalg.norm(t),1e-12)))
    for name,(lo,hi) in base.SEI_K_EDGES.items():
        if e.min()<=lo and hi<=e.max():
            mask=(e>=lo)&(e<=hi); row[name+'_window_nrmse']=base._map_metrics(cube[...,mask].sum(-1),rec[...,mask].sum(-1))['nrmse']
    for name in edges:
        ep,a=audit.edge_net(e,t,name); _,b=audit.edge_net(e,q,name)
        for k,v in audit.metrics(ep,a,b).items(): row[name+'_'+k]=v
        if name=='O_K':
            # Exploratory feature interval selected from ID945 development plot, not a calibrated chemical marker.
            band=(ep>=535)&(ep<=541)
            if band.sum()>=4:
                aa,bb=a[:,band],b[:,band]; en=ep[band]; valid=(aa.sum(1)>0)&(bb.sum(1)>0)
                row['O_K_feature_valid_fraction']=float(valid.mean())
                if valid.any(): row['O_K_feature_peak_mae_eV']=float(np.abs(en[aa[valid].argmax(1)]-en[bb[valid].argmax(1)]).mean())
            row['O_K_reference_peak_at_upper_boundary_fraction']=float(np.mean(a.argmax(1)>=len(ep)-2))
    return row


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--synthetic',action='store_true');g.add_argument('--dm4',type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[3,7,42,101,2026]);p.add_argument('--budget',type=float,default=.10)
    p.add_argument('--scenario-full-local-dose',type=float,required=True,help='Assumed full-dwell disk fluence, e-/A^2; not inferred from DM4')
    p.add_argument('--temperature-k',type=float,default=96.3);p.add_argument('--kv',type=float,default=200.)
    p.add_argument('--max-ratio',type=float,default=.9);p.add_argument('--out-dir',type=Path,required=True)
    a=p.parse_args()
    if not all(np.isfinite(v) and v>0 for v in (a.budget,a.scenario_full_local_dose,a.temperature_k,a.kv,a.max_ratio)) or a.budget>1 or a.max_ratio>=1 or any(s<0 for s in a.seeds): p.error('Invalid scenario or budget')
    if a.synthetic:
        _,cube,e=physics.generate_synthetic_sei_cube(seed=42); name='synthetic'; gain=2.;source='synthetic'; digest=None
    else:
        path=a.dm4.resolve();train=(eq.ROOT/'data'/'train').resolve()
        if path.parent!=train or not path.name.startswith(('id936_','id945_','id964_')) or path.suffix.lower()!='.dm4': p.error('Training IDs only')
        ds=base.load_dm4_cube(path);cube,e=ds.cube,ds.energy_axis;name=ds.name;source=str(path);digest=hashlib.sha256(path.read_bytes()).hexdigest();gain=gain_estimate(np.asarray(cube,float),e)
    cube=np.asarray(cube,float);ny,nx,nch=cube.shape;n=ny*nx;flat=cube.reshape(n,nch);xy=np.array([(x,y) for y in range(ny) for x in range(nx)])
    budget=round(a.budget*n);avg=budget/n;dc=min(physics.critical_dose_by_phase(a.kv,a.temperature_k).values());cap=min(1.,a.max_ratio*dc/a.scenario_full_local_dose)
    out=a.out_dir;out.mkdir(parents=True,exist_ok=True)
    scope=dict(dataset=name,source=source,source_sha256=digest,scope='static replay; assumed non-overlapping disk fluence cap; no physical safety or dynamic damage claim',gain=gain,gain_note='full recorded reference simulator calibration, not a policy observation',budget=budget,actual_fraction=avg,assumed_full_local_dose=a.scenario_full_local_dose,kv=a.kv,temperature_K=a.temperature_k,limiting_model_dc=dc,max_ratio=a.max_ratio,dwell_cap=cap,seeds=a.seeds)
    (out/'protocol.json').write_text(json.dumps(scope,indent=2),encoding='utf-8')
    if cap+1e-12<avg:
        print(f'INFEASIBLE: max dwell {cap:.6f} < mean required {avg:.6f}. No measurements performed.');return
    if budget<=0: p.error('Budget too small')
    edges=supported(e); pilot_pts=base._make_uniform_grid(nx,ny,max(4,round(.10*n))); pilot=np.array([y*nx+x for x,y in pilot_pts]);remaining=np.setdiff1d(np.arange(n),pilot)
    if len(remaining)==0: p.error('Grid too small')
    rows=[];trace=[]
    for seed in a.seeds:
        initial=acquire(flat,pilot,np.full(len(pilot),avg),gain,seed,nx)
        risk,feature=pilot_weights(e,initial,xy,pilot,edges)
        dw=np.full(n,avg);dw[remaining]=allocate(risk[remaining],budget-len(pilot)*avg,avg*.5,cap)
        assert abs(dw.sum()-budget)<1e-7 and dw.max()<=cap+1e-10
        for label,dwell in [('uniform_dense',np.full(n,avg)),('adaptive_dense',dw)]:
            obs=np.empty_like(flat);obs[pilot]=initial;obs[remaining]=acquire(flat,remaining,dwell[remaining],gain,seed,nx)
            for denoise in (False,True):
                q=obs
                if denoise:
                    m=PCA(n_components=min(8,n-1,nch),svd_solver='randomized',random_state=seed);q=np.maximum(m.inverse_transform(m.fit_transform(obs)),0)
                method=label+('_PCA' if denoise else '')
                row=dict(seed=seed,strategy=method,samples=n,pilot_samples=len(pilot),effective_dwell_units=float(dwell.sum()),min_dwell=float(dwell.min()),max_dwell=float(dwell.max()),max_modeled_ratio=float(dwell.max()*a.scenario_full_local_dose/dc),pilot_feature=feature,**score(cube,q.reshape(cube.shape),e,edges));rows.append(row)
                print(seed,method,f'NRMSE={row["map_nrmse"]:.6f}',f'cubeL2={row["cube_relative_l2"]:.6f}',f'ratio={row["max_modeled_ratio"]:.4f}',flush=True)
            trace.append(dict(seed=seed,strategy=label,pilot_indices=pilot.tolist(),dwell_row_major=dwell.tolist()))
    write_csv(out/'trials.csv',rows); summary=[]
    for method in dict.fromkeys(r['strategy'] for r in rows):
        rr=[r for r in rows if r['strategy']==method]; s=dict(strategy=method,seeds=len(rr),pilot_feature=rr[0]['pilot_feature'])
        for k in rr[0]:
            if k!='seed' and isinstance(rr[0][k],(float,int)):
                v=[r[k] for r in rr];s[k+'_mean']=float(np.mean(v));s[k+'_sd']=float(np.std(v,ddof=1)) if len(v)>1 else 0.
        summary.append(s)
    write_csv(out/'summary.csv',summary);(out/'dwell_trace.json').write_text(json.dumps(trace),encoding='utf-8');print('Saved:',out.resolve())

if __name__=='__main__':main()
