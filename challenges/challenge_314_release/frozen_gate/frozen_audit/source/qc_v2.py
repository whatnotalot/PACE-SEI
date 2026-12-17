"""PACE-SEI 3.14: robust reference-covariance and independent-repeat QC.
Replay only. No EELS-specific dose model on AFM. No physical novelty ground truth.
"""
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.fft import dct
from scipy.linalg import eigh

class RobustQC:
    def fit(self, ref, noise):
        ref=np.asarray(ref,float); self.noise=float(noise)
        if ref.ndim!=2 or len(ref)<16 or ref.shape[1]<16 or not np.isfinite(ref).all() or noise<=0: raise ValueError('invalid reference/noise')
        self.n=ref.shape[1]; self.k=min(32,max(8,self.n//5))
        # The threshold uses reference roughness as well as detector SD: preserve narrow native features.
        high=ref-median_filter(ref,size=(1,5),mode='nearest')
        self.spike_cut=np.quantile(abs(high),.995,axis=0)+4*noise
        z=self.features(ref); self.center=np.median(z,axis=0)
        # Winsorize covariance contributions, not measured spectra. Retain signed coefficients.
        dz=z-self.center; mad=1.4826*np.median(abs(dz),axis=0)+noise
        clipped=np.clip(dz,-5*mad,5*mad)
        cov=clipped.T@clipped/max(1,len(z)-1)
        # Shrink reference covariance towards its diagonal; floor includes independent read noise.
        cov=.9*cov+.1*np.diag(np.diag(cov))+(noise**2+.0001)*np.eye(self.k)
        w,v=eigh(cov); self.whiten=(v/np.sqrt(w))@v.T
        return self
    def clean(self,y):
        y=np.atleast_2d(y); med=median_filter(y,size=(1,5),mode='nearest'); return np.where(abs(y-med)>self.spike_cut,med,y)
    def features(self,y):
        return dct(self.clean(y),type=2,norm='ortho',axis=1)[:,:self.k]
    def residual(self,y):
        return (self.features(y)-self.center)@self.whiten
    def first_score(self,y):
        z=self.residual(y); return np.mean(z*z,axis=1)
    def confirm(self,a,b):
        # Cross energy rewards persistent departures; independent mean-zero noise cancels in expectation.
        u,v=self.residual(a),self.residual(b)
        cross=np.mean(u*v,axis=1); disagreement=np.mean((u-v)**2,axis=1)
        # Lower score for non-repeatable departures; avoid claiming broad persistent signals are physical.
        return cross/(1+.25*disagreement)
