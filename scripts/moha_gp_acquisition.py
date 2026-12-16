"""PACE-SEI development prototype: observed-only sequential GP sampling.
Fixed full dwell; static replay, not a physical damage interlock. Uses the team's
unchanged linear interpolator to isolate the acquisition-policy effect.
Copy this file into Mick-Hack-26/scripts/ before running.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
import benchmark_active_eels as base

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (0.05, 0.10, 0.15, 0.25)
LENGTH_PX = 3.0
NOISE_VAR = 0.02
EDGE_WEIGHT = 0.5


def evaluate(ds, strategy, pts):
    ny, nx, _ = ds.cube.shape
    v = np.asarray([ds.cube[y, x, :] for x, y in pts], dtype=float)
    recon = base._linear_reconstruct(pts, v, nx, ny)
    truth = ds.cube.sum(axis=-1)
    pred = recon.sum(axis=-1)
    m = base._map_metrics(truth, pred)
    missing = np.ones((ny, nx), dtype=bool)
    for x, y in pts:
        missing[y, x] = False
    span = np.ptp(truth)
    missing_rmse = np.sqrt(np.mean((truth[missing] - pred[missing])**2)) / span if missing.any() and span > 0 else None
    row = dict(dataset=ds.name, strategy=strategy, samples_used=len(pts), total_pixels=nx*ny,
               fraction_sampled=len(pts)/(nx*ny), nominal_scan_reduction=nx*ny/len(pts),
               map_nrmse=m['nrmse'], map_pearson_r=m['pearson_r'], unmeasured_nrmse_full_range=missing_rmse)
    e = ds.energy_axis
    for name, (lo, hi) in base.SEI_K_EDGES.items():
        if ds.energy_units.lower() == 'ev' and lo >= e.min() and hi <= e.max():
            mask = (e >= lo) & (e <= hi)
            if mask.any():
                em = base._map_metrics(ds.cube[:,:,mask].sum(-1), recon[:,:,mask].sum(-1))
                row[name+'_nrmse'] = em['nrmse']
                row[name+'_pearson_r'] = em['pearson_r']
    return row


def select_gp(ds, budget, edge_weight):
    ny, nx, _ = ds.cube.shape
    n = nx*ny
    xy = np.array([(x,y) for y in range(ny) for x in range(nx)], dtype=float)
    # Matérn-3/2 prior with fixed length scale; no fitting on held-out data.
    d = np.sqrt(3)*cdist(xy, xy)/LENGTH_PX
    cov = (1+d)*np.exp(-d)
    selected = np.zeros(n, dtype=bool)
    points = []
    def observe(i):
        x,y = map(int,xy[i]); return float(ds.cube[y,x,:].sum())
    init = base._make_uniform_grid(nx,ny,min(9,budget))
    init_idx = [y*nx+x for x,y in init]
    init_y = [observe(i) for i in init_idx]
    center = float(np.mean(init_y)); scale = max(float(np.std(init_y)), abs(center)*1e-6, 1e-8)
    mean = np.zeros(n)
    def update(i, value):
        nonlocal cov, mean
        assert not selected[i]
        col = cov[:,i].copy()
        denom = float(cov[i,i])+NOISE_VAR
        mean += col*((value-center)/scale-mean[i])/denom
        cov -= np.outer(col,col)/denom
        selected[i] = True
        points.append(tuple(map(int,xy[i])))
    for i,v in zip(init_idx,init_y): update(i,v)
    while len(points) < budget:
        sd = np.sqrt(np.maximum(np.diag(cov),0))
        gy,gx = np.gradient(mean.reshape(ny,nx))
        grad = np.hypot(gx,gy).ravel()
        # Gradient is of the GP prediction, never of the unseen reference.
        gscale = max(float(np.max(grad[~selected])),1e-12)
        score = sd*(1+edge_weight*np.clip(grad/gscale,0,1))
        score[selected] = -np.inf
        i = int(np.argmax(score)); update(i,observe(i))
    assert len(points) == budget and len(set(points)) == budget
    return points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    m=p.add_mutually_exclusive_group(required=True)
    m.add_argument('--synthetic',action='store_true')
    m.add_argument('--dm4',type=Path)
    p.add_argument('--budgets',nargs='+',type=float,default=list(BUDGETS))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out-dir',type=Path,required=True)
    a=p.parse_args()
    if any(not 0<b<=1 for b in a.budgets): p.error('budgets must be in (0,1]')
    if a.synthetic: ds=base.build_synthetic_sei_cube()
    else:
        path=a.dm4.resolve(); train=(ROOT/'data'/'train').resolve()
        if path.parent != train or not path.name.startswith(('id936_','id945_','id964_')):
            p.error('Development runs must use a permitted data/train session.')
        ds=base.load_dm4_cube(path)
    ny,nx,_=ds.cube.shape; n=ny*nx
    rows=[]; traces=[]
    for frac in a.budgets:
        k=max(4,min(n,round(frac*n)))
        for strat in ('random','uniform_grid','coarse_plus_gradient','gp_uncertainty','gp_edge_uncertainty'):
            if strat in base.ALL_STRATEGIES:
                _,_,_, pts=base.evaluate_standalone(ds,strat,frac,a.seed)
                pts=[tuple(map(int,pt)) for pt in pts]
            else: pts=select_gp(ds,k,EDGE_WEIGHT if strat=='gp_edge_uncertainty' else 0)
            assert len(pts)==k and len(set(pts))==k
            row=evaluate(ds,strat,pts); row['target_budget_frac']=frac; rows.append(row)
            traces.append(dict(strategy=strat,budget_frac=frac,points_xy=pts))
            print(f'{strat:23} {k:4}/{n}  NRMSE={row["map_nrmse"]:.6f}  r={row["map_pearson_r"]:.6f}',flush=True)
    a.out_dir.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (a.out_dir/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    (a.out_dir/'acquisition_trace.json').write_text(json.dumps(dict(scope='static replay, full dwell; no physical interlock',seed=a.seed,length_px=LENGTH_PX,noise_var=NOISE_VAR,edge_weight=EDGE_WEIGHT,rows=rows,traces=traces),indent=2),encoding='utf-8')
    print('Saved:',a.out_dir.resolve())

if __name__=='__main__': main()
