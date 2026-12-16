"""Independent nine-strategy equal-dwell comparison for PACE-SEI.
Training only. Static EELS replay, not microscope trajectory hardware simulation.
These are explicitly defined proxies, NOT verified reproductions of teammates' code.
Preserves the frozen evaluation, source files, and existing experiment directories.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
import scipy, sklearn
import matplotlib.pyplot as plt
import moha_adaptive_dwell as ad
import moha_equal_dose as eq
import moha_training_finalize as tf
base, physics = eq.base, eq.physics
METHODS=('Low-Dwell Raster','Variable-Dwell Event','Interlaced Leapfrog','Uniform Grid','Poisson-Disk (Blue)','GP-UCB Adaptive','Random Sub-Sample','Archimedes Spiral','Lissajous Curve')
SEEDS=(3,7,42,101,2026)
DEFINITIONS={
 'Low-Dwell Raster':'All pixels in row-major raster order, identical dwell.',
 'Variable-Dwell Event':'Uniform pilot (10% of locations) at mean dwell, observed-only edge-noise risk (intensity fallback), bounded allocation to other pixels, pilot then raster. Not hardware event detection.',
 'Interlaced Leapfrog':'Same sample set as Uniform Grid, alternate first and last remaining raster-ordered point. Order-only control; identical static measurements and reconstruction expected.',
 'Uniform Grid':'Team baseline uniform grid with corners, raster-ordered.',
 'Poisson-Disk (Blue)':'Random greedy minimum-separation acceptance on pixel grid; relax radius by 0.9 until exact count. Discrete proxy, not continuous Poisson process.',
 'GP-UCB Adaptive':'Matérn-3/2, length 3 px, normalized integrated intensity, fixed observation variance .02, initial 9 grid points, sequential mean + 2 posterior SD. Only acquired points observed.',
 'Random Sub-Sample':'Team corner-anchored random baseline, seeded.',
 'Archimedes Spiral':'Normalized elliptical Archimedean spiral, 0.75*sqrt(k) turns, quantized to grid, equally indexed unique first-visit positions.',
 'Lissajous Curve':'Normalized Lissajous 7:9, phase pi/2, quantized grid, equally indexed unique first-visit positions.'}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def as_ids(pts,nx):return np.array([int(y)*nx+int(x) for x,y in pts],dtype=int)
def curve_ids(x,y,nx,ny,k):
    a=np.clip(np.rint(x),0,nx-1).astype(int)+nx*np.clip(np.rint(y),0,ny-1).astype(int)
    _,first=np.unique(a,return_index=True); ids=a[np.sort(first)]
    if len(ids)<k:raise ValueError(f'Curve covers {len(ids)} distinct pixels; need {k}. No arbitrary fill.')
    return ids[np.rint(np.linspace(0,len(ids)-1,k)).astype(int)]
def poisson(xy,k,seed):
    rng=np.random.default_rng(seed); order=rng.permutation(len(xy)); chosen=[]; near=np.full(len(xy),np.inf)
    radius=.85*np.sqrt(len(xy)/k)
    while len(chosen)<k:
        for i in order:
            if near[i]>=radius:
                chosen.append(int(i)); near=np.minimum(near,np.linalg.norm(xy-xy[i],axis=1));near[i]=-np.inf
                if len(chosen)==k:break
        radius*=.9
        if radius<1e-9:raise RuntimeError('Failed exact Poisson disk count')
    return np.asarray(chosen)
def gp_ucb(flat,xy,nx,ny,k,gain,seed):
    # All sparse methods use exactly full dwell; initial observations are the only normalization input.
    init=as_ids(base._make_uniform_grid(nx,ny,min(9,k)),nx)
    z=ad.acquire(flat,init,np.ones(len(init)),gain,seed,nx).sum(1)
    center=float(z.mean()); scale=max(float(z.std()),abs(center)*1e-6,1e-8)
    d=np.sqrt(3)*cdist(xy,xy)/3.;cov=(1+d)*np.exp(-d);mu=np.zeros(len(xy)); used=np.zeros(len(xy),bool);points=[]
    def update(i,value):
        col=cov[:,i].copy(); den=float(cov[i,i])+.02
        mu[:]+=col*((value-center)/scale-mu[i])/den
        cov[:]-=np.outer(col,col)/den
        used[i]=True;points.append(int(i))
    for i,v in zip(init,z):update(i,v)
    while len(points)<k:
        s=mu+2*np.sqrt(np.maximum(cov.diagonal(),0)); s[used]=-np.inf;i=int(np.argmax(s))
        v=ad.acquire(flat,[i],[1.],gain,seed,nx)[0].sum();update(i,v)
    return np.asarray(points)
def make_plans(flat,e,nx,ny,k,gain,seed,gp):
    n=nx*ny;xy=np.column_stack((np.arange(n)%nx,np.arange(n)//nx));avg=k/n;dc=min(physics.critical_dose_by_phase(200.,96.3).values())
    grid=np.sort(as_ids(base._make_uniform_grid(nx,ny,k),nx)); allids=np.arange(n)
    yield METHODS[0],allids,np.full(n,avg)
    pilot=np.sort(as_ids(base._make_uniform_grid(nx,ny,max(4,k)),nx)); rest=np.setdiff1d(allids,pilot)
    initial=ad.acquire(flat,pilot,np.full(len(pilot),avg),gain,seed,nx)
    risk,_=ad.pilot_weights(e,initial,xy,pilot,ad.supported(e)); cap=min(.30,.9*dc/100.)
    dw=ad.allocate(risk[rest],k-len(pilot)*avg,avg*.5,cap)
    yield METHODS[1],np.r_[pilot,rest],np.r_[np.full(len(pilot),avg),dw]
    leap=np.empty(k,int);leap[::2]=grid[:(k+1)//2];leap[1::2]=grid[::-1][:k//2]
    yield METHODS[2],leap,np.ones(k)
    yield METHODS[3],grid,np.ones(k)
    yield METHODS[4],poisson(xy,k,seed),np.ones(k)
    yield METHODS[5],gp,np.ones(k)
    yield METHODS[6],as_ids(base._sample_random(nx,ny,k,seed),nx),np.ones(k)
    t=np.linspace(0,1, max(50000,n*100)); theta=t*(2*np.pi*.75*np.sqrt(k))
    yield METHODS[7],curve_ids((nx-1)/2*(1+t*np.cos(theta)),(ny-1)/2*(1+t*np.sin(theta)),nx,ny,k),np.ones(k)
    t=t*2*np.pi
    yield METHODS[8],curve_ids((nx-1)/2*(1+np.sin(7*t+np.pi/2)),(ny-1)/2*(1+np.sin(9*t)),nx,ny,k),np.ones(k)
def metrics_plan(ids,dw,nx,ny,k):
    n=nx*ny
    if len(ids)!=len(dw) or len(np.unique(ids))!=len(ids) or np.any(ids<0) or np.any(ids>=n):raise AssertionError('Invalid coordinates/revisits')
    if not np.isfinite(dw).all() or min(dw)<=0 or max(dw)>1+1e-12 or not np.isclose(dw.sum(),k,atol=1e-8,rtol=0):raise AssertionError('Budget invalid')
    xy=np.column_stack((ids%nx,ids//nx)); steps=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    dc=min(physics.critical_dose_by_phase(200.,96.3).values()); ratio=100*float(max(dw))/dc
    return dict(samples=len(ids),coverage=len(ids)/n,nominal_exposure_fraction=float(dw.sum()/n),effective_dwell_units=float(dw.sum()),min_dwell=float(min(dw)),max_dwell=float(max(dw)),local_ratio_at_100=ratio,local_ratio_at_397_3468=397.3468*float(max(dw))/dc,feasible_at_100=ratio<=.9+1e-12,total_step_px=float(steps.sum()),mean_step_px=float(steps.mean()),max_step_px=float(steps.max()),p95_step_px=float(np.percentile(steps,95)))
def evaluate(ds,id,gain,seeds,out):
    cube=np.asarray(ds.cube,float);e=np.asarray(ds.energy_axis,float);ny,nx,nch=cube.shape;n=nx*ny;k=round(.1*n);flat=cube.reshape(n,nch);xy=np.column_stack((np.arange(n)%nx,np.arange(n)//nx));edges=ad.supported(e)
    assert ds.energy_units.lower()=='ev' and np.isfinite(cube).all() and k>=9
    gp=gp_ucb(flat,xy,nx,ny,k,gain,seeds[0]) # full-dwell acquisition is deterministic in existing replay
    rows=[];traces=[]; panels={}; trajectories={}
    for seed in seeds:
        control={}
        for name,ids,dw in make_plans(flat,e,nx,ny,k,gain,seed,gp):
            plan=metrics_plan(ids,dw,nx,ny,k)
            # Canonical ordering ensures identical sample set/dwell gives identical reconstruction, independent of traversal order.
            idx=np.argsort(ids); ii=ids[idx]; dd=dw[idx];pts=[(int(i%nx),int(i//nx)) for i in ii]
            obs=ad.acquire(flat,ii,dd,gain,seed,nx)
            for rank in (0,8):
                v=obs
                if rank:
                    m=PCA(n_components=min(rank,len(ii)-1,nch),svd_solver='randomized',random_state=seed);v=np.maximum(m.inverse_transform(m.fit_transform(obs)),0.)
                rec=eq.reconstruct(pts,v,ny,nx)
                if not np.isfinite(rec).all():raise AssertionError('Nonfinite reconstruction')
                label='PCA8' if rank else 'raw'; scores=ad.score(cube,rec,e,edges)
                for edge,(lo,hi) in base.SEI_K_EDGES.items():
                    if e.min()<=lo and hi<=e.max():
                        mask=(e>=lo)&(e<=hi); scores[edge+'_window_r']=base._map_metrics(cube[...,mask].sum(-1),rec[...,mask].sum(-1))['pearson_r']
                row=dict(dataset=id,method=name,seed=seed,reconstruction=label,**plan,**scores);rows.append(row)
                if name==METHODS[2]:control[label]=rec.copy()
                if name==METHODS[3]:np.testing.assert_array_equal(rec,control.pop(label))
                if seed==seeds[0]:panels[name,label]=rec.sum(-1)
                print(f'{id} {seed} {name:22} {label:4} map={scores["map_nrmse"]:.6f} cube={scores["cube_relative_l2"]:.6f} maxD/Dc={plan["local_ratio_at_100"]:.4f}',flush=True)
            traces.append(dict(dataset=id,seed=seed,method=name,ordered_xy=xy[ids].tolist(),dwell=dw.tolist()))
            if seed==seeds[0]:trajectories[name]=(xy[ids],dw)
    gt=cube.sum(-1);vmin,vmax=gt.min(),gt.max();
    for label in ('raw','PCA8'):
        fig,axs=plt.subplots(2,5,figsize=(20,8),layout='constrained'); im=None
        for ax,name in zip(axs.flat,['Reference']+list(METHODS)):
            pred=gt if name=='Reference' else panels[name,label];im=ax.imshow(pred,vmin=vmin,vmax=vmax,cmap='viridis'); ax.set_title(name+'\n'+('Recorded full dwell' if name=='Reference' else f'NRMSE={base._map_metrics(gt,pred)["nrmse"]:.5f}'),fontsize=10);ax.set_xlabel('x (px)');ax.set_ylabel('y (px)')
        fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.75,label='Integrated intensity (recorded-scale units)');fig.suptitle(f'{id} | matched ~10% nominal exposure | {label} | seed {seeds[0]}');fig.savefig(out/f'{id}_maps_{label}.png',dpi=140);plt.close(fig)
    fig,axs=plt.subplots(2,5,figsize=(20,8),layout='constrained')
    for ax,name in zip(axs.flat,['Reference']+list(METHODS)):
        ax.imshow(gt,cmap='gray',alpha=.55);ax.set_title(name,fontsize=10)
        if name!='Reference':
            xy0,dw=trajectories[name];ax.plot(xy0[:,0],xy0[:,1],lw=.45,color='tab:blue',alpha=.5);ax.scatter(xy0[:,0],xy0[:,1],c=dw,vmin=0,vmax=1,cmap='plasma',s=7)
        ax.set_xlim(-.5,nx-.5);ax.set_ylim(ny-.5,-.5)
    fig.suptitle(f'{id} | ordered sampled positions, first seed | display is not policy input');fig.savefig(out/f'{id}_trajectories.png',dpi=140);plt.close(fig)
    return rows,traces

def summary(rows):
    result=[]
    for key in dict.fromkeys((r['dataset'],r['method'],r['reconstruction']) for r in rows):
        rr=[r for r in rows if (r['dataset'],r['method'],r['reconstruction'])==key];s=dict(zip(('dataset','method','reconstruction'),key));s['seeds']=len(rr)
        for field in dict.fromkeys(k for r in rr for k in r):
            if field in (*s,'seed'):continue
            vals=[r[field] for r in rr if isinstance(r.get(field),(int,float,np.number)) and np.isfinite(r[field])]
            if vals:s[field+'_mean']=float(np.mean(vals));s[field+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.;s[field+'_n']=len(vals)
        result.append(s)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--synthetic',action='store_true');g.add_argument('--training',nargs='+',type=int,choices=[936,945,964]);p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));p.add_argument('--out-dir',required=True,type=Path);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or (a.training and len(set(a.training))!=len(a.training)):p.error('Distinct nonnegative seeds and distinct training IDs required')
    out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=False);rows=[];trace=[];sources=[]
    if a.synthetic:
        _,cube,e=physics.generate_synthetic_sei_cube(ny=20,nx=24,seed=42);datasets=[('synthetic',base.CubeDataset('synthetic','synthetic',cube,e,'eV'),2.,None)]
    else:
        datasets=[]
        for id in a.training:
            path=tf.training_path(id);ds=base.load_dm4_cube(path);datasets.append((str(id),ds,ad.gain_estimate(np.asarray(ds.cube,float),ds.energy_axis),sha(path)))
    for id,ds,gain,digest in datasets:
        r,t=evaluate(ds,id,gain,a.seeds,out);rows+=r;trace+=t;sources.append(dict(id=id,sha256=digest,gain=gain,shape=list(ds.cube.shape)))
    s=summary(rows);ad.write_csv(out/'trials.csv',rows);ad.write_csv(out/'summary.csv',s)
    ranking=[]
    for method in METHODS:
        for rec in ('raw','PCA8'):
            rr=[r for r in s if r['method']==method and r['reconstruction']==rec]
            ranking.append(dict(method=method,reconstruction=rec,sessions=len(rr),mean_session_cube_l2=float(np.mean([r['cube_relative_l2_mean'] for r in rr])),mean_session_map_nrmse=float(np.mean([r['map_nrmse_mean'] for r in rr])),mean_step_px=float(np.mean([r['mean_step_px_mean'] for r in rr])),all_feasible_at_100=all(r['feasible_at_100_mean']==1. for r in rr)))
    ranking.sort(key=lambda r:r['mean_session_cube_l2']);ad.write_csv(out/'ranking.csv',ranking)
    (out/'traces.json').write_text(json.dumps(trace),encoding='utf8');(out/'protocol.json').write_text(json.dumps(dict(scope=__doc__,definitions=DEFINITIONS,seed_list=a.seeds,sources=sources,budget='round(0.1*N) nominal dwell units; sparse full dwell; dense normalized; pilot included in budget',calibration='Full-reference gain scalar used solely for simulator calibration. No free survey or full reference used in selection.',physics='Static replay including infeasible comparator plans; 200 kV, 96.3 K, assumed nonoverlapping disk, ratios separate from hardware safety. Path lengths only in pixels; no flyback/time/damage modeled.',seeds_note='Fixed masks/full dwell can give repeated identical acquisitions; not independent specimens.',python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,code_hashes={Path(x).name:sha(x) for x in (__file__,ad.__file__,eq.__file__,tf.__file__,base.__file__,physics.__file__)}),indent=2),encoding='utf8');print('Saved',out,len(rows),'evaluations',flush=True)
if __name__=='__main__':main()
