"""Use the merged PACE-SEI DM4 reader for a controlled cross-modality replay.
This is a normalized-intensity perturbation test, not EELS dose simulation.
"""
import argparse,hashlib,json,sys,subprocess,time
from pathlib import Path
import numpy as np
from validate_spatial import ArrayReplay,run_seed,summarize,write_csv,NOISE

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=list(range(940,945)));a=p.parse_args()
    if min(a.seeds)<940 or len(set(a.seeds))!=len(a.seeds):p.error('distinct fresh seeds >=940 required')
    root=a.root.resolve();sys.path.insert(0,str(root/'src'));from dm4_reader import load_spectrum_image
    commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip();a.out.mkdir(parents=True,exist_ok=False)
    rows=[];metadata=[];start=time.time()
    for dataset_id in ('936','945','964','1385','1422'):
        matches=list((root/'data').glob('*/id'+dataset_id+'_*.dm4'))
        if len(matches)!=1:raise RuntimeError('expected exactly one file for '+dataset_id)
        path=matches[0];d=load_spectrum_image(path);cube=np.asarray(d['cube'],float);energy=np.asarray(d['energy'],float)
        if not np.isfinite(cube).all() or not np.isfinite(energy).all():raise ValueError('nonfinite recorded spectra')
        # 128 contiguous channel means preserve signed intensities, no clipping; no chemistry inference.
        chunks=np.array_split(np.arange(cube.shape[-1]),128);binned=np.stack([cube[...,i].mean(-1) for i in chunks],axis=-1)
        calls=0
        for seed in a.seeds:
            r=ArrayReplay(binned);rows+=run_seed(r,seed,'eels_'+dataset_id);calls+=r.calls;print('eels',dataset_id,seed,'PASS',r.calls,flush=True)
        metadata.append(dict(id=dataset_id,shape=list(cube.shape),bands=128,energy_eV_range=[float(energy.min()),float(energy.max())],data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),array_replay_reads=calls))
    write_csv(a.out/'trials.csv',rows);write_csv(a.out/'summary.csv',summarize(rows));(a.out/'protocol.json').write_text(json.dumps(dict(scope='merged DM4 reader, signed binned recorded background, injected synthetic labels; normalized intensity noise, not calibrated dose or physical truth',commit=commit,seeds=a.seeds,noise=NOISE,datasets=metadata,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('validate_spatial.py'),Path(__file__).with_name('spatial_qc.py'),root/'src'/'dm4_reader.py']},seconds=time.time()-start),indent=2));print('COMPLETE',len(rows),'arm-runs')
if __name__=='__main__':main()
