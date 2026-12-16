"""Training-only DTMicroscope native spectral parity and dose bookkeeping audit.
Does not start TEM-view, load held-out files, alter team sources, or call cloud APIs.
Runs on the team's Windows virtualenv. Full integration tests require real local files.
"""
from __future__ import annotations
import argparse, asyncio, hashlib, json, os, sys
from pathlib import Path
import numpy as np
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
import benchmark_active_eels as base
import moha_equal_dose as eq
ROOT=Path(__file__).resolve().parents[1]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def parse(r):
    if getattr(r,'is_error',False):raise RuntimeError(str(r))
    return base._parse_mcp_result(r)


async def run(out):
    server=ROOT/'mcp/dtmicroscope-mcp/server.py';train=ROOT/'data/train'
    env={**os.environ,'DTMICROSCOPE_OUT':str(out/'mcp_artifacts'),'STEM_BANK_CATALOG':str(ROOT/'data/material_catalog.csv')}
    transport=StdioTransport(command=sys.executable,args=[str(server)],env=env)
    report={'scope':__doc__,'server_sha256':sha(server),'datasets':[]}
    async with Client(transport) as c:
      async def call(name,args=None):return parse(await c.call_tool(name,args or {}))
      for id in (936,945,964):
        candidates=list(train.glob(f'id{id}_*.dm4'))
        if len(candidates)!=1 or candidates[0].resolve().parent!=train.resolve():raise RuntimeError(f'Expected exactly one training file for {id}')
        path=candidates[0];ds=base.load_dm4_cube(path);ny,nx,nch=ds.cube.shape
        info=await call('load_dataset',{'data_source':str(path.resolve()),'dose_budget':1.1})
        assert (info['grid_height_ny'],info['grid_width_nx'],info['spectral_channels'])==(ny,nx,nch)
        pts=[(0,0),(nx-1,0),(0,ny-1),(nx-1,ny-1),(nx//2,ny//2)]
        max_delta=0.;max_thin_delta=0.; gain=float(info['gain_adu_per_e'])
        for x,y in pts:
            await call('reset_session',{'dose_budget':1.1})
            spec=await call('acquire_spectrum',{'x':x,'y':y,'full_resolution':True,'dwell_fraction':1.,'seed':42})
            assert (spec['x'],spec['y'])==(x,y) and not spec['downsampled']
            np.testing.assert_allclose(spec['energy_axis'],ds.energy_axis,atol=5.1e-5,rtol=0)
            np.testing.assert_allclose(spec['spectrum'],ds.cube[y,x],atol=5.1e-7,rtol=1e-12)
            max_delta=max(max_delta,float(np.max(np.abs(np.asarray(spec['spectrum'])-ds.cube[y,x]))))
            # Re-read a native-resolution window without charging another acquisition.
            window=[float(ds.energy_axis[20]),float(ds.energy_axis[100])]
            cached=await call('acquire_spectrum',{'x':x,'y':y,'dwell_fraction':1.,'energy_window':window,'seed':42})
            assert cached['cached'] and abs(cached['effective_dose_units']-1.)<1e-6
            assert not cached['downsampled']
            mask=(ds.energy_axis>=window[0])&(ds.energy_axis<=window[1]);np.testing.assert_allclose(cached['spectrum'],ds.cube[y,x,mask],atol=5.1e-7,rtol=1e-12)
            # Independent reset: same pixel, seed, gain and dwell; compare local replay model.
            await call('reset_session',{'dose_budget':.1})
            thin=await call('acquire_spectrum',{'x':x,'y':y,'full_resolution':True,'dwell_fraction':.1,'seed':42})
            expected=eq.thin(ds.cube[y,x],.1,gain,np.random.default_rng(42))
            np.testing.assert_allclose(thin['spectrum'],expected,atol=5.1e-7,rtol=1e-12)
            max_thin_delta=max(max_thin_delta,float(np.max(np.abs(np.asarray(thin['spectrum'])-expected))))
            assert abs(thin['effective_dose_units']-.1)<1e-6
            try:await call('acquire_spectrum',{'x':(x+1)%nx,'y':y,'full_resolution':True,'dwell_fraction':.1,'seed':42})
            except Exception as exc:
                if 'budget' not in str(exc).lower():raise
            else:raise AssertionError('Expected budget rejection')
            status=await call('check_dose_budget');assert abs(status['effective_dose_units']-.1)<1e-6
        row=dict(id=id,sha256=sha(path),shape=[ny,nx,nch],gain=gain,points_tested=len(pts),max_native_abs_delta=max_delta,max_thinned_abs_delta=max_thin_delta,cache_no_double_charge=True,budget_rejection=True)
        report['datasets'].append(row);print('PASS',row,flush=True)
    (out/'bridge_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Saved',out/'bridge_report.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True);asyncio.run(run(a.out_dir.resolve()))
