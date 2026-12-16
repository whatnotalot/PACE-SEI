"""PACE-SEI Gap 4: exact matched nominal dwell budget, static replay only.
Run from the shared repo; synthetic or explicit ID945 train file only.
No TEM-view process, API calls, held-out inputs, or change to upstream code.
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
import benchmark_active_eels as base
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import sei_physics as physics

# Same thinning model as team's server.py at d293f93: floor ADU/g, binomial
# (Poisson for extremely large counts), optional Gaussian read noise, clipping.
def thin(spec, p, gain, rng, read_noise_e=3.0):
    if p >= 1.0 - 1e-12:
        return np.asarray(spec, dtype=float).copy()
    n = np.floor(np.maximum(np.asarray(spec, dtype=float), 0.0) / gain).astype(np.int64)
    k = (rng.poisson(n.astype(float)*p) if np.any(n > 1_000_000_000) else rng.binomial(n,p)).astype(float)
    if read_noise_e > 0:
        k += rng.normal(0.0, read_noise_e*np.sqrt(max(0.0,1.0-p)),size=spec.shape)
    return np.maximum(0.0,k*gain)

def reconstruct(points, obs, ny, nx):
    if len(points) == ny*nx:
        arr = np.empty((ny,nx,obs.shape[-1]),dtype=float)
        xy = np.asarray(points,dtype=int)
        arr[xy[:,1],xy[:,0]] = obs
        return arr
    return base._linear_reconstruct(points,obs,nx,ny)

def score(ds, recon, points, dwell, seed, strategy, gain, local_scenario):
    truth = np.asarray(ds.cube,dtype=float)
    ny,nx,nch = truth.shape
    e = ds.energy_axis
    gt_map, pred_map = truth.sum(-1), recon.sum(-1)
    met = base._map_metrics(gt_map,pred_map)
    units = len(points)*dwell
    row = dict(dataset=ds.name,seed=seed,strategy=strategy,samples=len(points),pixels=nx*ny,dwell_fraction=dwell,
               effective_dwell_units=units,nominal_exposure_fraction=units/(nx*ny),nominal_scan_reduction=nx*ny/units,
               gain_adu_per_e=gain,map_nrmse=met['nrmse'],map_pearson_r=met['pearson_r'],
               cube_rmse=float(np.sqrt(np.mean((recon-truth)**2))),
               cube_relative_l2=float(np.linalg.norm((recon-truth).ravel())/max(np.linalg.norm(truth.ravel()),1e-12)))
    if ds.energy_units.lower()=='ev':
        for name,(lo,hi) in base.SEI_K_EDGES.items():
            mask = (e>=lo)&(e<=hi)
            if lo>=e.min() and hi<=e.max() and mask.any():
                m=base._map_metrics(truth[:,:,mask].sum(-1),recon[:,:,mask].sum(-1))
                row[name+'_window_nrmse']=m['nrmse']; row[name+'_window_r']=m['pearson_r']
        gt_edges=physics.measure_k_edges(e,truth.mean((0,1)))
        pred_edges=physics.measure_k_edges(e,recon.mean((0,1)))
        for name,g in gt_edges.items():
            if name not in pred_edges: continue
            q=pred_edges[name]
            row[name+'_mean_jump_ratio_abs_error']=abs(q['jump_ratio']-g['jump_ratio'])
            if g['net_counts']>0 and q['net_counts']>0:
                row[name+'_mean_peak_abs_error_eV']=abs(q['peak_energy_ev']-g['peak_energy_ev'])
                row[name+'_mean_centroid_abs_error_eV']=abs(q['centroid_energy_ev']-g['centroid_energy_ev'])
    if local_scenario is not None:
        # Illustrative local, non-overlapping disk proxy only: not measured exposure.
        local = local_scenario*dwell
        row['scenario_peak_local_e_per_A2']=local
        ratios = physics.evaluate_phase_ratios(local,kv=200,temp_k=96.3)
        row['scenario_organic_D_over_Dc']=ratios['dose_over_critical_by_phase']['organic']
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--synthetic',action='store_true'); m.add_argument('--dm4',type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[3,7,42,101,2026]); p.add_argument('--gain',type=float)
    p.add_argument('--rank',type=int,default=8); p.add_argument('--scenario-full-local-dose',type=float)
    p.add_argument('--out-dir',type=Path,required=True)
    a=p.parse_args()
    if a.rank<1 or any(s<0 for s in a.seeds): p.error('rank must be positive; seeds nonnegative')
    if a.scenario_full_local_dose is not None and (not np.isfinite(a.scenario_full_local_dose) or a.scenario_full_local_dose<0): p.error('scenario dose must be finite and nonnegative')
    if a.synthetic:
        _,cube,e=physics.generate_synthetic_sei_cube(seed=42)
        ds=base.CubeDataset('synthetic_native_resolution','synthetic',cube,e,'eV')
        gain=2.0 if a.gain is None else a.gain
    else:
        path=a.dm4.resolve(); train=(ROOT/'data'/'train').resolve()
        if path.parent!=train or not path.name.startswith('id945_') or path.suffix.lower()!='.dm4': p.error('Only ID945 in data/train is allowed for Gap 4 development.')
        ds=base.load_dm4_cube(path); gain=1.995 if a.gain is None else a.gain
    if not np.isfinite(gain) or gain<=0: p.error('gain must be finite and positive')
    ny,nx,_=ds.cube.shape; n=ny*nx; budget=round(0.10*n); k=round(0.25*n)
    if budget<4 or k<budget: p.error('grid too small')
    all_pts=[(x,y) for y in range(ny) for x in range(nx)]
    uniform_a=base._make_uniform_grid(nx,ny,budget); uniform_c=base._make_uniform_grid(nx,ny,k)
    assert len(set(uniform_a))==budget and len(set(uniform_c))==k
    # Exact exposure matching, with rounding only in number of full-dwell units.
    plans=[('A_sparse_full',uniform_a,1.0),('B_dense_low',all_pts,budget/n),('C_hybrid',uniform_c,budget/k)]
    rows=[]; traces=[]
    for seed in a.seeds:
        for name,pts,dwell in plans:
            assert abs(len(pts)*dwell-budget)<1e-9
            # Each location gets an independent, reproducible random stream.
            obs=np.asarray([thin(ds.cube[y,x,:],dwell,gain,np.random.default_rng(np.random.SeedSequence([seed,y,x]))) / dwell for x,y in pts])
            methods=[(name,obs)]
            if name!='A_sparse_full':
                # Fit solely to measured, dwell-normalized spectra; no reference access.
                rank=min(a.rank,obs.shape[0]-1,obs.shape[1])
                model=PCA(n_components=rank,svd_solver='randomized',random_state=seed)
                methods.append((name+'_PCA',np.maximum(model.inverse_transform(model.fit_transform(obs)),0)))
            for label,v in methods:
                recon=reconstruct(pts,v,ny,nx)
                assert recon.shape==ds.cube.shape and np.isfinite(recon).all()
                row=score(ds,recon,pts,dwell,seed,label,gain,a.scenario_full_local_dose); rows.append(row)
                print(f'{seed:4} {label:18} n={len(pts):4} p={dwell:.6f} units={len(pts)*dwell:.2f} NRMSE={row["map_nrmse"]:.6f} r={row["map_pearson_r"]:.6f}',flush=True)
            traces.append(dict(seed=seed,plan=name,dwell_fraction=dwell,points_xy=pts))
    out=a.out_dir; out.mkdir(parents=True,exist_ok=True)
    def write_csv(path, records):
        fields=list(dict.fromkeys(k for r in records for k in r))
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(records)
    write_csv(out/'equal_dose_trials.csv',rows)
    summary=[]
    for name in dict.fromkeys(r['strategy'] for r in rows):
        rr=[r for r in rows if r['strategy']==name]
        s=dict(strategy=name,noise_seeds=len(rr),samples=rr[0]['samples'],dwell_fraction=rr[0]['dwell_fraction'],effective_dwell_units=rr[0]['effective_dwell_units'])
        for key in rr[0]:
            if key in ('map_nrmse','map_pearson_r','cube_relative_l2','scenario_organic_D_over_Dc') or key.endswith(('_window_nrmse','_window_r','_abs_error','_abs_error_eV')):
                values=[r[key] for r in rr if key in r]; s[key+'_mean']=float(np.mean(values)); s[key+'_sd']=float(np.std(values,ddof=1)) if len(values)>1 else 0.0
        summary.append(s)
    write_csv(out/'equal_dose_summary.csv',summary)
    (out/'equal_dose_protocol.json').write_text(json.dumps(dict(scope='static replay and modeled shot/read noise; no dynamic damage or physical interlock',source=ds.source_path,gain=gain,gain_note='fixed nominal calibration, synthetic planted 2 or ID945 reported 1.995 unless overridden',reference='recorded or fixed synthetic reference, not pristine ground truth',budget_full_dwell_units=budget,actual_fraction=budget/n,pca_rank=a.rank,seeds=a.seeds,scenario_full_local_dose=a.scenario_full_local_dose,rows=rows,traces=traces),indent=2),encoding='utf-8')
    print('Saved:',out.resolve())
if __name__=='__main__': main()
