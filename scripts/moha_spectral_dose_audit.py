"""Training-only PACE-SEI spectral fidelity audit and conditional dose feasibility.
No live MCP, held-out inputs, or physical microscope control.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import moha_equal_dose as eq
base, physics = eq.base, eq.physics

def edge_net(e, spectra, name):
    """Same positive pre-edge power-law fit as team scorer, without rounding."""
    w=physics.K_EDGE_WINDOWS[name]
    pre=(e>=w['pre'][0]) & (e<=w['pre'][1])
    post=(e>=w['post'][0]) & (e<=w['post'][1])
    if pre.sum()<4 or post.sum()<4:
        raise ValueError('Missing spectral windows')
    x=np.log(e[pre]); ep=e[post]; a=spectra[:,pre]
    pos=a>0; y=np.log(np.where(pos,a,1.))
    n=pos.sum(1); sx=(pos*x).sum(1); sy=(pos*y).sum(1)
    sxx=(pos*x*x).sum(1); sxy=(pos*x*y).sum(1)
    den=n*sxx-sx*sx
    ok=(n>=4)&(den>1e-12)
    slope=np.divide(n*sxy-sx*sy,den,out=np.zeros_like(sx),where=ok)
    intercept=np.divide(sy-slope*sx,n,out=np.zeros_like(sx),where=ok)
    bg=np.exp(intercept[:,None]+slope[:,None]*np.log(ep))
    bg[~ok]=np.median(a[~ok],axis=1)[:,None]
    return ep,np.maximum(spectra[:,post]-bg,0.)

def metrics(ep,truth,pred):
    t=truth.sum(1); p=pred.sum(1)
    ok=(t>0)&(p>0)&np.isfinite(t)&np.isfinite(p)
    if not ok.any():
        return {'valid_pixels':0,'total_pixels':len(t)}
    a,b=truth[ok],pred[ok]
    peak=np.abs(ep[a.argmax(1)]-ep[b.argmax(1)])
    centroid=np.abs(a@ep/a.sum(1)-b@ep/b.sum(1))
    rel=np.linalg.norm(b-a,axis=1)/np.linalg.norm(a,axis=1)
    # Pixelwise argmax errors are diagnostics, not calibrated chemical-state estimates.
    return dict(valid_pixels=int(ok.sum()),total_pixels=len(t),
        peak_mae_eV=float(peak.mean()),peak_p90_eV=float(np.quantile(peak,.9)),
        peak_within_one_channel_fraction=float(np.mean(peak<=np.median(np.diff(ep))+1e-8)),
        centroid_mae_eV=float(centroid.mean()),median_relative_net_l2=float(np.median(rel)))

def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--synthetic',action='store_true');g.add_argument('--dm4',type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[3,7,42,101,2026])
    p.add_argument('--out-dir',type=Path,required=True)
    a=p.parse_args()
    if a.synthetic:
        _,cube,e=physics.generate_synthetic_sei_cube(seed=42)
        gain=2.;name='synthetic'
    else:
        path=a.dm4.resolve()
        if path.parent!=(eq.ROOT/'data'/'train').resolve() or not path.name.startswith('id945_') or path.suffix.lower()!='.dm4':
            p.error('Only ID945 in data/train is allowed.')
        ds=base.load_dm4_cube(path);cube,e=ds.cube,ds.energy_axis;gain=1.995;name=ds.name
    cube=np.asarray(cube,dtype=float);ny,nx,nch=cube.shape;n=ny*nx
    budget=round(.10*n);k=round(.25*n)
    plans=[('A_sparse_full',base._make_uniform_grid(nx,ny,budget),1.),
           ('B_dense_low',[(x,y) for y in range(ny) for x in range(nx)],budget/n),
           ('C_hybrid',base._make_uniform_grid(nx,ny,k),budget/k)]
    out=a.out_dir;out.mkdir(parents=True,exist_ok=True)
    rows=[];mean_rows=[];plots={}
    for edge in ('C_K','O_K','F_K'):
        ep,net=edge_net(e,cube.reshape(-1,nch),edge)
        plots[edge]=(ep,net)
    for seed in a.seeds:
        for label,pts,dwell in plans:
            assert len(set(pts))==len(pts) and abs(len(pts)*dwell-budget)<1e-9
            obs=np.asarray([eq.thin(cube[y,x],dwell,gain,np.random.default_rng(np.random.SeedSequence([seed,y,x])))/dwell for x,y in pts])
            methods=[(label,obs)]
            if label!='A_sparse_full':
                model=PCA(n_components=min(8,len(pts)-1,nch),svd_solver='randomized',random_state=seed)
                methods.append((label+'_PCA',np.maximum(model.inverse_transform(model.fit_transform(obs)),0)))
            for method,values in methods:
                rec=eq.reconstruct(pts,values,ny,nx)
                for edge,(ep,t) in plots.items():
                    _,pred=edge_net(e,rec.reshape(-1,nch),edge)
                    row=dict(seed=seed,strategy=method,edge=edge,**metrics(ep,t,pred))
                    rows.append(row)
                # Fit the area-averaged spectrum separately, matching previous scoring.
                ep,t=edge_net(e,cube.mean((0,1))[None,:],'O_K')
                _,q=edge_net(e,rec.mean((0,1))[None,:],'O_K')
                for en,tv,pv in zip(ep,t[0],q[0]):
                    mean_rows.append(dict(seed=seed,strategy=method,energy_eV=float(en),reference=float(tv),reconstructed=float(pv)))
    write_csv(out/'local_edge_trials.csv',rows);write_csv(out/'oxygen_mean_spectra.csv',mean_rows)
    summary=[]
    for method in dict.fromkeys(r['strategy'] for r in rows):
        for edge in plots:
            rr=[r for r in rows if r['strategy']==method and r['edge']==edge]
            s=dict(strategy=method,edge=edge,seeds=len(rr))
            for key in rr[0]:
                if key not in ('strategy','edge','seed'):
                    vals=[r[key] for r in rr if key in r]
                    s[key+'_mean']=float(np.mean(vals))
            summary.append(s)
    write_csv(out/'local_edge_summary.csv',summary)
    # Show all O_K mean spectra for one noise seed; same absolute signal scale.
    fig,ax=plt.subplots(figsize=(9,5))
    for method in dict.fromkeys(r['strategy'] for r in mean_rows):
        rr=[r for r in mean_rows if r['strategy']==method and r['seed']==a.seeds[0]]
        if method=='A_sparse_full':
            ax.plot([r['energy_eV'] for r in rr],[r['reference'] for r in rr],color='black',lw=2,label='Reference')
        ax.plot([r['energy_eV'] for r in rr],[r['reconstructed'] for r in rr],label=method,alpha=.8)
    ax.set(xlabel='Energy loss (eV)',ylabel='Background-subtracted counts',title=f'{name}: mean O K-edge, seed {a.seeds[0]}')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'oxygen_mean_spectra.png',dpi=150);plt.close(fig)
    # Scenario only: actual probe current, size, specimen T and dwell are unknown.
    dc=physics.critical_dose_by_phase(200,96.3)['organic']
    scenario=[]
    for dwell_us in (20.,19980.01998001998):
        for current in (.001,.01,.1,1.,10.):
            for label,pts,f in plans:
                electrons=current*1e-12*dwell_us*1e-6*f/physics.E_CHARGE
                local=electrons/np.pi # 2 A diameter disk
                scenario.append(dict(strategy=label,current_pA=current,assumed_full_dwell_us=dwell_us,
                    assumed_probe_diameter_A=2.,assumed_temp_K=96.3,voltage_kV=200,
                    local_e_per_A2=local,organic_model_Dc=dc,D_over_Dc=local/dc,
                    below_model_limit=local<dc,max_current_pA_for_D_eq_Dc=dc*np.pi*physics.E_CHARGE/(dwell_us*1e-18*f)))
    write_csv(out/'conditional_dose_scenarios.csv',scenario)
    (out/'scope.json').write_text(json.dumps(dict(scope='Static replay; local edge argmax/centroid diagnostics; not physical safety validation',dataset=name,seeds=a.seeds,model='team gain, thinning, PCA and linear interpolation; disk-dose scenarios only',unknown=['actual incident probe current','actual probe size','actual specimen temperature','whether recorded detector exposure equals beam-on pixel dwell','prior dose']),indent=2),encoding='utf-8')
    for s in summary:
        if s['edge']=='O_K': print(s)
    print('Saved:',out.resolve())
if __name__=='__main__': main()
