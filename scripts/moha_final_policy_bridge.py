"""Training-only live DTMicroscope replay of frozen dense/PCA8 policy.
One additional integration seed; not a new reserved evaluation. Uses reference-derived
simulator gain and an explicitly hypothetical nonoverlapping local-dose scenario.
TEM-view footprint scenario is evaluated separately and rejected before acquisition.
No hardware control, dynamic material damage, cloud calls or team source changes.
"""
from __future__ import annotations
import argparse, asyncio, hashlib, json, math, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
FREEZE = '534ce2f190f774c689bf36f4aacd36a5b7e0bf1612f97fa0d8e79ad4f84f0b99'

def require(condition, message):
    if not condition: raise RuntimeError(message)

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def decision(full, dwell, dc, limit=.9):
    require(all(math.isfinite(x) and x>0 for x in (full,dwell,dc,limit)) and dwell<=1 and limit<=1, 'Invalid scenario')
    ratio=full*dwell/dc
    return {'full_local_dose':full,'dwell_fraction':dwell,'local_ratio':ratio,'max_ratio':limit,'permitted':ratio<=limit,'max_dwell_fraction':min(1.,limit*dc/full)}

def self_test():
    assert decision(100,.1,28.2143)['permitted']
    assert not decision(397.3468,.1,28.2143)['permitted']
    assert abs(decision(397.3468,.1,28.2143)['max_dwell_fraction']-.0639060639219946)<1e-10
    for bad in (0,-1,float('nan')):
        try: decision(bad,.1,28.2143)
        except RuntimeError: pass
        else: raise AssertionError('Invalid parameter accepted')
    print('PASS: conditional feasibility and invalid-input checks; no MCP launched')

async def run(out):
    import moha_frozen_evaluation as f
    import moha_training_finalize as t
    from sklearn.decomposition import PCA
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport
    results=ROOT/'results/moha_validation'
    manifest=results/'frozen_policy.json'
    require(digest(manifest)==FREEZE,'Unexpected freeze hash')
    m=f.verify(manifest)
    report=read(results/'live_twin_v2/live_twin_report.json')
    tv=report['temview_physics']; dc=tv['multiphase_sei_calibration']['at_20_e_a2']['critical_dose_by_phase_e_per_a2']['organic']
    full=tv['dual_dose_regimes_100nm_32x32_1pA']['full_raster']['local_probe_dose_e_per_a2']
    path=t.training_path(945); ds=t.base.load_dm4_cube(path)
    cube=np.asarray(ds.cube,dtype=float); ny,nx,nch=cube.shape; n=ny*nx; budget=round(.1*n); p=budget/n
    cap=float(m['scenario']['max_ratio']); full_hyp=float(m['scenario']['full_local_dose'])
    live_dec=decision(full,p,dc,cap); hypothetical=decision(full_hyp,p,dc,cap)
    require(not live_dec['permitted'] and hypothetical['permitted'],'Unexpected scenario feasibility')
    require(not out.exists(),'Use new output directory')
    out.mkdir(parents=True)
    protocol={'scope':__doc__,'freeze_sha256':FREEZE,'dataset_sha256':digest(path),'seed':42,'seed_method':'one integer generated from SeedSequence([42,y,x]); matched independent local replay, not identical RNG streams to frozen trials','temview_scenario':live_dec,'hypothetical_replay_scenario':hypothetical,'effective_budget':budget,'dwell_fraction':p}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    print('REJECTED live TEM-view footprint scenario:',live_dec,flush=True)
    server=ROOT/'mcp/dtmicroscope-mcp/server.py'
    env={**os.environ,'DTMICROSCOPE_OUT':str(out/'mcp_artifacts')}
    transport=StdioTransport(command=sys.executable,args=[str(server)],env=env)
    obs=np.empty_like(cube); expected=np.empty_like(cube); max_delta=0.
    async with Client(transport) as c:
        async def call(name,args=None):
            r=await c.call_tool(name,args or {})
            require(not getattr(r,'is_error',False),str(r))
            return t.base._parse_mcp_result(r)
        info=await call('load_dataset',{'data_source':str(path),'dose_budget':budget})
        require((info['grid_height_ny'],info['grid_width_nx'],info['spectral_channels'])==(ny,nx,nch),'Shape mismatch')
        gain=float(info['gain_adu_per_e']); require(math.isfinite(gain) and gain>0,'Invalid gain')
        for y in range(ny):
            for x in range(nx):
                index=y*nx+x; seed=int(np.random.SeedSequence([42,y,x]).generate_state(1)[0])
                require(hypothetical['permitted'] and (index+1)*p<=budget+1e-9,'Pre-acquisition modeled cap/budget exceeded')
                r=await call('acquire_spectrum',{'x':x,'y':y,'full_resolution':True,'dwell_fraction':p,'seed':seed})
                require((r['x'],r['y'])==(x,y) and not r['downsampled'] and not r['cached'],'Unexpected returned spectrum')
                np.testing.assert_allclose(r['energy_axis'],ds.energy_axis,atol=5.1e-5,rtol=0)
                v=np.asarray(r['spectrum'],float); q=t.eq.thin(cube[y,x],p,gain,np.random.default_rng(seed))
                np.testing.assert_allclose(v,q,atol=5.1e-7,rtol=1e-12)
                max_delta=max(max_delta,float(np.max(np.abs(v-q))))
                require(abs(float(r['effective_dose_units'])-(index+1)*p)<1.1e-6,'Ledger mismatch')
                obs[y,x]=v/p; expected[y,x]=q/p
            print(f'PASS row {y+1}/{ny}',flush=True)
        status=await call('check_dose_budget'); require(status['samples_used']==n and abs(status['effective_dose_units']-budget)<1e-6,'Final ledger mismatch')
    def score(a):
        z=a.reshape(n,nch); model=PCA(n_components=8,svd_solver='randomized',random_state=42)
        rec=np.maximum(model.inverse_transform(model.fit_transform(z)),0).reshape(cube.shape)
        return {method:{k:float(v) for k,v in t.ad.score(cube,b,ds.energy_axis,t.ad.supported(ds.energy_axis)).items() if math.isfinite(float(v))} for method,b in [('raw',a),('PCA8',rec)]}
    a,b=score(obs),score(expected)
    require(digest(manifest)==FREEZE,'Freeze changed')
    output={**protocol,'gain':gain,'shape':list(cube.shape),'max_native_thinned_abs_delta':max_delta,'final_ledger':status,'live_metrics':a,'matched_offline_metrics':b,'server_sha256':digest(server)}
    (out/'report.json').write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf8')
    print('PASS full policy replay:',{k:{m:v[m] for m in ('map_nrmse','cube_relative_l2')} for k,v in a.items()},flush=True)
    print('Saved',out/'report.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); p.add_argument('--out-dir',type=Path); a=p.parse_args()
    if a.self_test:self_test()
    elif a.out_dir:asyncio.run(run(a.out_dir.resolve()))
    else:p.error('Specify --self-test or --out-dir')
