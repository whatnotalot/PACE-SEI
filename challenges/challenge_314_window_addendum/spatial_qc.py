"""Spatial reference predictor with held-out reference residuals and repeat QC.
Reference-only hyperparameter selection; no test labels or full cube used.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve
from scipy.ndimage import gaussian_filter1d,median_filter

class SpatialQC:
    def fit(self, ref, ids, shape, noise):
        ref=np.asarray(ref,float); self.shape=shape; self.noise=float(noise); self.xy=self.coord(ids); self.ref=ref
        d=cdist(self.xy,self.xy,'sqeuclidean'); n=len(ref); self.mean=ref.mean(0); centered=ref-self.mean
        # Choose kernel scale and regularization via reference-only leave-one-out prediction error.
        best=None
        for length in (.04,.08,.16,.32,.64):
            for ridge in (.0001,.003,.03,.15):
                K=np.exp(-d/(2*length**2))+ridge*np.eye(n)
                f=cho_factor(K); inv=cho_solve(f,np.eye(n)); a=cho_solve(f,centered); loo=a/np.diag(inv)[:,None]
                err=np.median(np.mean(loo**2,axis=1))+.25*np.mean(loo**2)
                if best is None or err<best[0]:best=(err,length,ridge,f,a,loo)
        _,self.length,self.ridge,self.factor,self.alpha,loo=best
        # Native residual variability including narrow native features.
        self.loo=loo; sm=gaussian_filter1d(loo,2,axis=1); self.scale=np.maximum(np.sqrt(np.mean(sm**2,axis=0)),noise*.25)
        self.rough_scale=float(np.sqrt(np.mean((loo-sm)**2)))
        return self
    def coord(self,ids):
        return np.column_stack(np.unravel_index(np.asarray(ids,int),self.shape))/np.maximum(np.array(self.shape)-1,1)
    def residual(self,y,ids):
        k=np.exp(-cdist(self.coord(ids),self.xy,'sqeuclidean')/(2*self.length**2)); base=self.mean+k@self.alpha
        return np.asarray(y)-base
    def features(self,y,ids):
        r=self.residual(y,ids); med=median_filter(r,size=(1,5),mode='nearest'); clean=np.where(abs(r-med)>4*self.noise+4*self.rough_scale,med,r)
        smooth=gaussian_filter1d(clean,2,axis=1); high=clean-smooth
        # A wide coherent spectral departure should exceed the reference prediction floor.
        z=smooth/np.sqrt(self.scale**2+self.noise**2*.14)
        rough=np.sqrt(np.maximum(np.mean(high**2,axis=1)-self.noise**2*.8-self.rough_scale**2,0))
        return z,rough
    def first_score(self,y,ids):
        z,h=self.features(y,ids);return np.mean(z*z,axis=1)/(1+12*h)
    def confirm(self,a,b,ids):
        u,h=self.features(a,ids);v,j=self.features(b,ids); cross=np.mean(u*v,axis=1); delta=np.mean((u-v)**2,axis=1)
        return cross/(1+12*np.maximum(h,j))/(1+.1*delta)
