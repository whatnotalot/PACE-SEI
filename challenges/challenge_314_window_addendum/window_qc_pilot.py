"""Experimental masked spectral-window prediction. Replay only; no physical labels.
Window positions/widths fixed across channels, not chosen from injected labels.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.linalg import solve

class WindowQC:
    def fit(self, reference, noise):
        r=np.asarray(reference,float); self.noise=float(noise)
        if r.ndim!=2 or len(r)<32 or r.shape[1]<32 or not np.isfinite(r).all() or noise<=0:
            raise ValueError('invalid reference or noise')
        self.n=r.shape[1]; self.groups=np.array_split(np.arange(self.n),32)
        local=r-median_filter(r,size=(1,5),mode='nearest')
        self.spike_cut=np.quantile(abs(local),.995,axis=0)+4*noise
        self.bins=np.zeros((self.n,32))
        for j,g in enumerate(self.groups):self.bins[g,j]=1/len(g)
        f=r@self.bins; self.mean=f.mean(0); x=f-self.mean
        noise_var=noise**2/np.array([len(g) for g in self.groups]);self.w=[];self.scales=[];self.bias=[]
        for width in (2,4,8):
            for start in range(0,32-width+1,max(1,width//2)):
                inside=np.arange(start,start+width); keep=np.setdiff1d(np.arange(32),np.arange(max(0,start-1),min(32,start+width+1)))
                X=x[:,keep]; t=x[:,inside].mean(1); cov=X.T@X
                # Ridge includes the expected predictor read variance plus weak regularization.
                reg=len(x)*(noise_var[keep]+.01*max(float(np.mean(np.var(X,axis=0))),1e-8))
                M=cov+np.diag(reg); inv=solve(M,np.eye(len(keep)),assume_a='pos'); beta=inv@(X.T@t)
                leverage=1/len(x)+np.sum((X@inv)*X,axis=1)
                loo=(t-X@beta)/np.maximum(1-leverage,1e-8)
                w=np.zeros(32); w[inside]=1/width; w[keep]=-beta
                # Baseline scatter and propagated detector noise (independent bins).
                center=float(np.median(loo)); spread=float(np.sqrt(np.mean((loo-center)**2)))
                self.w.append(w);self.scales.append(max(np.sqrt(spread**2+np.sum(w*w*noise_var)),1e-8));self.bias.append(center)
        self.w=np.array(self.w).T; self.scales=np.array(self.scales);self.bias=np.array(self.bias)
        return self
    def features(self, y):
        a=np.atleast_2d(np.asarray(y,float)); med=median_filter(a,size=(1,5),mode='nearest'); clean=np.where(abs(a-med)>self.spike_cut,med,a)
        z=((clean@self.bins-self.mean)@self.w-self.bias)/self.scales
        # Penalize high-frequency departures above the reference noise floor.
        rough=np.sqrt(np.mean((a-clean)**2,axis=1))
        return z,rough
    def first_score(self,y):
        z,h=self.features(y);return np.max(abs(z),axis=1)/(1+6*h)
    def confirm(self,a,b):
        u,h=self.features(a);v,j=self.features(b)
        support=np.where(u*v>0,np.minimum(abs(u),abs(v)),0.)
        return np.max(support,axis=1)/(1+6*np.maximum(h,j))
