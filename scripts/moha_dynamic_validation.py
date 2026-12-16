"""PACE-SEI synthetic dynamic dose validation. No real or held-out files read.
Model extension: analytic exposure-integrated spectra, based on the phase terms
in src/sei_physics.py. Independent, non-overlapping disk probes; not calibrated
hardware safety, not an experimental damage prediction, not TEM-view parity.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import benchmark_active_eels as base
import moha_equal_dose as eq
import moha_spectral_dose_audit as audit
from sklearn.decomposition import PCA
physics = eq.physics


def survival_average(before, delta, dc):
    """Mean exp(-D/Dc) throughout an exposure; stable at zero dose."""
    z = np.asarray(delta, float)/dc
    factor = np.ones_like(z)
    np.divide(-np.expm1(-z), z, out=factor, where=z!=0)
    return np.exp(-np.asarray(before,float)/dc)*factor


class DynamicSEI:
    def __init__(self, ny=32, nx=32, full_dose=20., scale=1., max_ratio=.9):
        self.ny,self.nx=ny,nx
        self.e=np.arange(240.,752.,.5)
        dc_map=physics.critical_dose_by_phase(200.,96.3)
        self.dc=np.array([dc_map[k] for k in ("organic","li2co3","li2o","lif")])
        self.full_dose,self.scale,self.max_ratio=full_dose,scale,max_ratio
        self.ledger=np.zeros(ny*nx)
        yy,xx=np.mgrid[:ny,:nx];r=np.hypot(yy-ny/2,xx-nx/2)
        f=np.exp(-.5*(r/4.2)**2);o=np.exp(-.5*((r-6)/2.4)**2);c=np.exp(-.5*((r-9.2)/2.6)**2)
        org=np.clip(1-.65*f-.45*o-.35*c,.15,1.)
        self.w=np.stack([org,c,o,f],axis=-1).reshape(-1,4)
        e=self.e; bg=120*(e/240)**-3.1
        def edge(on,width,amp):return amp*.5*(1+np.tanh((e-on)/width))*(on/np.maximum(e,on))**2.5
        def g(c,s,a):return a*np.exp(-.5*((e-c)/s)**2)
        self.s0=np.stack([bg+edge(284,1.5,42)+g(285.3,1.2,18)+g(290.3,1,26)+edge(532,2,18),bg+edge(284.5,1.5,34)+g(290.4,.9,44)+edge(532.5,1.8,28)+g(535.2,1.6,20),bg+edge(532,1.6,48)+g(536,1.8,32),bg+edge(685,1.6,32)+g(690.5,1.5,28)])
        self.sq=np.stack([g(285.3,1.2,10)-g(290.3,1,26)-edge(532,2,7.2),-g(290.4,.9,44)-g(535.2,1.6,10),-g(536,1.8,9.6),-g(690.5,1.5,5.6)])
        self.reference=(self.w@self.s0)*scale # noise-free, zero-dose expectation in electron-count units
    def expected(self,i,before,delta):
        q=1-survival_average(before,delta,self.dc)
        return (self.w[i]@self.s0+(self.w[i]*q)@self.sq)*self.scale
    def acquire(self,i,p,rng,guard=True):
        if not 0<p<=1 or not np.isfinite(p): raise ValueError('invalid dwell')
        delta=p*self.full_dose; before=self.ledger[i]; after=before+delta
        if guard and after>self.max_ratio*self.dc.min()+1e-9: raise ValueError('modeled local cap exceeded')
        rate=self.expected(i,before,delta)
        obs=np.maximum(0.,rng.poisson(np.maximum(rate*p,0))+rng.normal(0.,3.,len(rate)))/p
        self.ledger[i]=after
        return obs,rate


def tests():
    m=DynamicSEI(full_dose=20)
    i=500; np.testing.assert_allclose(m.expected(i,0,0),m.reference[i],rtol=1e-12)
    np.testing.assert_allclose(m.expected(i,0,20),.5*(m.expected(i,0,10)+m.expected(i,10,10)),rtol=1e-12)
    q1=1-survival_average(0,1,m.dc);q2=1-survival_average(0,20,m.dc);assert np.all(q2>q1)
    m.acquire(i,1,np.random.default_rng(1));old=m.ledger.copy()
    try:m.acquire(i,1,np.random.default_rng(1))
    except ValueError:pass
    else:raise AssertionError('repeat should be rejected')
    np.testing.assert_array_equal(m.ledger,old)
    return ['zero-dose equality','split-exposure integral consistency','monotonic dose response','cumulative revisit rejection without ledger mutation']


def metrics(ref,rec,e):
    m=base._map_metrics(ref.sum(-1),rec.sum(-1))
    row={'map_nrmse':m['nrmse'],'map_pearson_r':m['pearson_r'],'cube_relative_l2':float(np.linalg.norm(rec-ref)/np.linalg.norm(ref))}
    for name,(lo,hi) in base.SEI_K_EDGES.items():
        mask=(e>=lo)&(e<=hi)
        row[name+'_window_nrmse']=base._map_metrics(ref[...,mask].sum(-1),rec[...,mask].sum(-1))['nrmse']
    # Feature integral, not a chemical concentration estimate. Compare net spectra using the fixed team windows.
    for name in physics.K_EDGE_WINDOWS:
        _,a=audit.edge_net(e,ref.reshape(-1,len(e)),name);_,b=audit.edge_net(e,rec.reshape(-1,len(e)),name)
        row[name+'_net_relative_l2']=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12))
    return row


def write_csv(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[3,7,42,101,2026]);p.add_argument('--scenarios',nargs='+',type=float,default=[20,100,300]);p.add_argument('--count-scales',nargs='+',type=float,default=[1,100]);a=p.parse_args()
    if any(not np.isfinite(v) or v<=0 for v in a.scenarios+a.count_scales) or any(s<0 for s in a.seeds):p.error('invalid scenario or seed')
    out=a.out_dir;out.mkdir(parents=True,exist_ok=True);checks=tests();print('PASS:',', '.join(checks),flush=True)
    n=1024;budget=round(.10*n);rows=[];plans=[]
    for full in a.scenarios:
      for scale in a.count_scales:
       for f in (.10,.25,.40,.50,1.):
        k=round(f*n);dwell=budget/k;m=DynamicSEI(full_dose=full,scale=scale);ratio=dwell*full/m.dc.min();feasible=ratio<=m.max_ratio+1e-12
        plan=dict(full_local_dose=full,count_scale=scale,coverage=k/n,samples=k,dwell=dwell,nominal_units=budget,modeled_max_ratio=ratio,feasible=feasible)
        plans.append(plan)
        if not feasible:continue
        pts=base._make_uniform_grid(32,32,k);idx=[y*32+x for x,y in pts];assert len(set(idx))==k
        for seed in a.seeds:
          m=DynamicSEI(full_dose=full,scale=scale);obs=[];noiseless=[]
          for i in idx:
            v,r=m.acquire(i,dwell,np.random.default_rng(np.random.SeedSequence([seed,i])));obs.append(v);noiseless.append(r)
          assert abs(m.ledger.sum()-budget*full)<1e-6 and m.ledger.max()/m.dc.min()<=m.max_ratio+1e-9
          obs=np.array(obs);noiseless=np.array(noiseless);ref=m.reference.reshape(32,32,-1)
          # Damage-only metric at measured points, independent of reconstruction and shot noise.
          dmg=float(np.linalg.norm(noiseless-m.reference[idx])/np.linalg.norm(m.reference[idx]))
          weighted_damage=float(np.sum((1-np.exp(-m.ledger[:,None]/m.dc))*m.w)/np.sum(m.w))
          rec=eq.reconstruct(pts,obs,32,32);rows.append({**plan,'seed':seed,'reconstruction':'raw','measured_damage_only_relative_l2':dmg,'weighted_final_model_damage':weighted_damage,**metrics(ref,rec,m.e)})
          model=PCA(n_components=8,svd_solver='randomized',random_state=seed);v=np.maximum(model.inverse_transform(model.fit_transform(obs)),0);rec=eq.reconstruct(pts,v,32,32);rows.append({**plan,'seed':seed,'reconstruction':'PCA8','measured_damage_only_relative_l2':dmg,'weighted_final_model_damage':weighted_damage,**metrics(ref,rec,m.e)})
        print(f'dose={full:g} scale={scale:g} coverage={k/n:.3f} ratio={ratio:.3f}: {len(a.seeds)} seeds complete',flush=True)
    write_csv(out/'feasibility.csv',plans);write_csv(out/'trials.csv',rows)
    summaries=[]
    for key in dict.fromkeys((r['full_local_dose'],r['count_scale'],r['coverage'],r['reconstruction']) for r in rows):
        rr=[r for r in rows if (r['full_local_dose'],r['count_scale'],r['coverage'],r['reconstruction'])==key];s={k:rr[0][k] for k in plans[0]};s['reconstruction']=key[-1];s['noise_seeds']=len(rr)
        for k in rr[0]:
            if k not in s and k!='seed':s[k+'_mean']=float(np.mean([r[k] for r in rr]));s[k+'_sd']=float(np.std([r[k] for r in rr],ddof=1)) if len(rr)>1 else 0.
        summaries.append(s)
    write_csv(out/'summary.csv',summaries)
    (out/'protocol.json').write_text(json.dumps(dict(scope=__doc__,budget=budget,pixels=n,temperature_K=96.3,kv=200,dc_by_phase=physics.critical_dose_by_phase(200,96.3),max_ratio=.9,seeds=a.seeds,scenarios=a.scenarios,count_scales=a.count_scales,checks=checks,physics_sha256=hashlib.sha256(Path(physics.__file__).read_bytes()).hexdigest(),note='Poisson plus 3-electron read noise; synthetic expected electrons chosen by scenario count scale, no physical dose/count calibration. One visit per point in benchmark. No scan overhead, probe overlap, or diffusion. PCA fit only observed spectra. No held-out files accessed.'),indent=2),encoding='utf8')
    print('Saved',out.resolve(),flush=True)

if __name__=='__main__':main()
