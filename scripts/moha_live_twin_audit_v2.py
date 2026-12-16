"""Run existing team dual-twin checks against the explicitly audited TEM-view clone.
Training-only DTMicroscope inputs. No changes to frozen policy, no hardware control.
This is an integration smoke test, not a closed-loop damage or safety validation.
"""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import math
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIN = '24edba1afa176b804c26f479ba1a11b149ae435e'
LOCK = 'tools/temview-mcp/package-lock.json'

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()

def validate_audit(report):
    meta = report.get('metadata', {}).get('vulnerabilities', {})
    require(meta.get('total') == 0 and not report.get('error'), 'Audit not clean or missing metadata')
    require(not report.get('vulnerabilities'), 'Audit contains vulnerability entries')

def check_npz(path):
    require(path.is_file() and path.stat().st_size > 0, f'Missing output: {path.name}')
    arrays, metadata = {}, {}
    # TEM-view archives may contain non-NPY entries (e.g. metadata.json).
    # Check ZIP integrity and read actual NPY arrays without enabling pickle.
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), f'Duplicate archive member: {path.name}')
        require(z.testzip() is None, f'Corrupt archive: {path.name}')
        with np.load(path, allow_pickle=False) as f:
            for member in names:
                if member.endswith('/'):
                    continue
                if not member.endswith('.npy'):
                    raw = z.read(member)
                    metadata[member] = {'size_bytes': len(raw),
                                        'sha256': hashlib.sha256(raw).hexdigest()}
                    continue
                a = f[member]
                require(isinstance(a, np.ndarray), f'Invalid NPY member: {member}')
                key = member[:-4]
                row = {'shape': list(a.shape), 'dtype': str(a.dtype), 'size': int(a.size)}
                if np.issubdtype(a.dtype, np.number):
                    require(np.isfinite(a).all(), f'Nonfinite numeric array: {member}')
                    row['finite'] = True
                arrays[key] = row
    require(any(x.get('finite') and x['size'] > 1 for x in arrays.values()), 'No nontrivial numeric array')
    return {'sha256': sha(path), 'arrays': arrays, 'metadata_members': metadata}

async def run(tv, audit_path, out, include_dt):
    tv = tv.resolve()
    require(tv != (ROOT / 'external/TEM-view').resolve(), 'Use audited clone, not original installation')
    require(git(tv, 'rev-parse', 'HEAD') == PIN, 'Unexpected TEM-view source revision')
    status = git(tv, 'status', '--porcelain', '--untracked-files=all')
    require(all(line.strip() == 'M '+LOCK for line in status.splitlines()), 'Unexpected changes in audited clone: '+status)
    require(shutil.which('node') is not None, 'Node missing')
    require((tv/'tools/temview-mcp/server.mjs').is_file(), 'TEM-view server missing')
    require((tv/'tools/temview-mcp/node_modules').is_dir(), 'Dependencies missing')
    audit = json.loads(audit_path.read_text(encoding='utf-8-sig'))
    validate_audit(audit)
    require(not out.exists(), 'Output directory exists; preserve previous attempt')
    # Import the reviewed team implementation only after preflight. Do not call run_all or _resolve_paths.
    sys.path.insert(0, str(ROOT/'src'))
    import coupled_twin as ct
    import sei_physics as physics
    out.mkdir(parents=True, exist_ok=False)
    provenance = {'scope': __doc__, 'temview_commit': PIN, 'temview_status': status,
                  'audit_report_sha256': sha(audit_path), 'temview_lock_sha256': sha(tv/LOCK),
                  'team_commit': git(ROOT, 'rev-parse', 'HEAD'), 'coupled_twin_sha256': sha(ct.__file__),
                  'physics_sha256': sha(physics.__file__), 'started_utc': datetime.now(timezone.utc).isoformat()}
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf8')
    xyz = out/'sei_mosaic.xyz'
    meta = physics.generate_sei_mosaic_xyz(xyz)
    require(xyz.is_file() and int(xyz.read_text().splitlines()[0]) == meta['total_atoms'], 'XYZ atom count mismatch')
    tv_result = await asyncio.wait_for(ct._run_temview_checks(tv, xyz, out, offline=False), timeout=600)
    require(tv_result.get('mode') == 'live_temview_mcp_unmodified', 'Live TEM-view not used')
    (out/'temview_raw_helper_result.json').write_text(json.dumps(tv_result, indent=2), encoding='utf8')
    files = {name: check_npz(out/name) for name in ('temview_sei_mosaic_stem.npz','temview_sei_mosaic_eels.npz')}
    # Report discrepancies, do not silently force assumed dose to match the simulator.
    a = tv_result['mof_cryo_ln2_footprint_nominal']
    b = tv_result['mof_cryo_ln2_footprint_10pct_dwell']
    nominal = float(a['scan_dose_e_a2']); low = float(b['scan_dose_e_a2'])
    require(math.isfinite(nominal) and nominal > 0 and math.isfinite(low) and low >= 0, 'Invalid footprint fluence')
    ratio = low/nominal
    result = {'provenance': provenance, 'xyz': meta, 'temview_physics': tv_result,
              'npz_artifacts': files, 'footprint_low_to_nominal_ratio': ratio,
              'footprint_ratio_matches_nominal_0p1': math.isclose(ratio, 0.1, rel_tol=0.02, abs_tol=1e-8),
              'warning': 'The upstream helper passes an explicit dose and a scan plan. A ratio mismatch must be interpreted from tool semantics, not treated as a measured damage result. Some team helper fields have defaults; inspect raw model provenance before any physical claim.'}
    (out/'temview_report.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    print('TEM-view smoke completed. Footprint ratio:', ratio, flush=True)
    if include_dt:
        train = ROOT/'data/train'
        paths = list(train.glob('id945_*.dm4'))
        require(len(paths)==1 and paths[0].resolve().parent==train.resolve(), 'Expected exactly one training ID945')
        dt = await asyncio.wait_for(ct._run_dtmicroscope_checks(ROOT/'mcp/dtmicroscope-mcp', ROOT/'data/material_catalog.csv', {'id945': paths[0]}, out), timeout=600)
        require(set(dt.get('datasets', {}))=={'id945'}, 'Training-only empirical checks incomplete')
        result['dtmicroscope_empirical'] = dt
    result['finished_utc'] = datetime.now(timezone.utc).isoformat()
    (out/'live_twin_report.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf8')
    print('Saved', out/'live_twin_report.json', flush=True)

def self_test():
    import tempfile
    validate_audit({'metadata':{'vulnerabilities':{'total':0}}, 'vulnerabilities':{}})
    try: validate_audit({'metadata':{'vulnerabilities':{'total':1}}})
    except RuntimeError: pass
    else: raise AssertionError('Audit gate failed')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test.npz'; np.savez(p, image=np.arange(4).reshape(2,2))
        with zipfile.ZipFile(p, 'a') as z:
            z.writestr('metadata.json', '{"test":true}')
        checked = check_npz(p)
        require(checked['arrays']['image']['shape']==[2,2], 'NPZ check failed')
        require('metadata.json' in checked['metadata_members'], 'Mixed archive metadata not recorded')
        only_metadata = Path(tmp)/'metadata_only.npz'
        with zipfile.ZipFile(only_metadata, 'w') as z:
            z.writestr('metadata.json', '{}')
        try: check_npz(only_metadata)
        except RuntimeError: pass
        else: raise AssertionError('Metadata-only archive accepted')
        np.savez(p,image=np.array([1,np.nan]))
        try: check_npz(p)
        except RuntimeError: pass
        else: raise AssertionError('Nonfinite output not rejected')
    print('PASS: audit gate, mixed NPZ/metadata archive, metadata-only rejection, nonfinite-array rejection (no MCP process launched)')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true');p.add_argument('--tv-root',type=Path)
    p.add_argument('--audit-report',type=Path);p.add_argument('--out-dir',type=Path)
    p.add_argument('--include-dt',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test()
    else:
        if not all((a.tv_root,a.audit_report,a.out_dir)):p.error('Specify --tv-root, --audit-report and --out-dir')
        asyncio.run(run(a.tv_root,a.audit_report.resolve(),a.out_dir.resolve(),a.include_dt))
