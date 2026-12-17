"""Fail-closed selective decision layer. No hardware control.
A selective control must be independently established as preserving specimen response
while suppressing the specified artifact. A normal repeat does not meet that contract.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from calibrated_qc import scored

@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    pair_score: float
    control_score: float | None
    contrast: float | None

def contrast(first, second, control):
    a,b,c=map(lambda x:np.asarray(x,dtype=float),(first,second,control))
    if a.shape!=b.shape or a.shape!=c.shape or a.ndim!=2 or not all(np.isfinite(x).all() for x in (a,b,c)):
        raise ValueError('incompatible or nonfinite registered spectra')
    return np.sqrt(np.mean(gaussian_filter1d((a+b)/2-c,2,axis=-1)**2,axis=-1))

def decisions(first,second,control,det,noise,pair_cut,contrast_cut,*,control_valid=False):
    a,b=map(lambda x:np.asarray(x,dtype=float),(first,second))
    if a.ndim!=2 or a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('invalid paired spectra')
    if not np.isfinite([noise,pair_cut,contrast_cut]).all() or min(noise,pair_cut,contrast_cut)<0:raise ValueError('invalid cutoffs/noise')
    ids=np.arange(len(a));p=scored(a,b,det,noise,ids,'qc_active')
    if control is not None:
        c=np.asarray(control,dtype=float);d=contrast(a,b,c);q=scored(a,c,det,noise,ids,'qc_active')
    else:d=q=None
    out=[]
    for i,v in enumerate(p):
        if v<pair_cut:state,why='not_confirmed','repeat score below cutoff; not evidence of physical absence'
        elif not control_valid or q is None:state,why='unresolved','no independently validated selective control'
        elif d[i]>contrast_cut:state,why='control_sensitive','changed under control; possible artifact or specimen response'
        elif q[i]<pair_cut:state,why='unresolved','control does not reproduce candidate'
        else:state,why='corroborated_candidate','persistent under validated selective control; not physical ground truth'
        out.append(Decision(state,why,float(v),None if q is None else float(q[i]),None if d is None else float(d[i])))
    return out
