"""Masked window prediction with distributed signed spectral support, replay only.
Fixed overlapping windows, no label-dependent location or shape features.
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.linalg import solve

class WindowQC:
    def fit(self, reference, noise):
        r=np.asarray(reference,float)
        if r.ndim!=2 or len(r)<32 or r.shape[1]<32 or not np.isfinite(r).all() or not np.isfinite(noise) or noise<=0:raise ValueError('invalid reference/noise')
        self.n=r.shape[1];self.groups=np.array_split(np.arange(self.n),32)
        local=r-median_filter(r,size=(1,5),mode='nearest');self.spike_cut=np.quantile(abs(local),.995,axis=0)+4*noise
        self.bins=np.zeros((self.n,32))
        for j,g in enumerate(self.groups):self.bins[g,j]=1/len(g)
        f=r@self.bins;self.mean=f.mean(0);x=f-self.mean;nv=noise**2/np.array([len(g) for g in self.groups]);weights=[];scales=[];bias=[];self.slices=[];offset=0
        for width in (4,8):
            for start in range(0,32-width+1,width//2):
                inside=np.arange(start,start+width);keep=np.setdiff1d(np.arange(32),np.arange(max(0,start-1),min(32,start+width+1)))
                X=x[:,keep];t=x[:,inside];reg=len(x)*(nv[keep]+.01*max(float(np.mean(np.var(X,axis=0))),1e-8))
                inv=solve(X.T@X+np.diag(reg),np.eye(len(keep)),assume_a='pos');beta=inv@(X.T@t)
                leverage=1/len(x)+np.sum((X@inv)*X,axis=1);loo=(t-X@beta)/np.maximum(1-leverage[:,None],1e-8)
                w=np.zeros((32,width));w[inside,np.arange(width)]=1;w[keep]=-beta
                center=np.median(loo,axis=0);spread=np.sqrt(np.mean((loo-center)**2,axis=0))
                weights.append(w);scales.append(np.maximum(np.sqrt(spread**2+(w*w).T@nv),1e-8));bias.append(center);self.slices.append(slice(offset,offset+width));offset+=width
        self.w=np.concatenate(weights,axis=1);self.scales=np.concatenate(scales);self.bias=np.concatenate(bias);return self
    def features(self,y):
        a=np.atleast_2d(np.asarray(y,float));med=median_filter(a,size=(1,5),mode='nearest');clean=np.where(abs(a-med)>self.spike_cut,med,a)
        z=((clean@self.bins-self.mean)@self.w-self.bias)/self.scales
        rough=np.sqrt(np.mean((a-clean)**2,axis=1));return z,rough
    def coherent(self,pos,neg):
        # At least 75% of the bins in one window must support the same signed change.
        # This is a morphology prior, not a physical artifact classifier.
        scores=[]
        for sl in self.slices:
            k=(sl.stop-sl.start)//4
            scores.append(np.maximum(np.partition(pos[:,sl],k,axis=1)[:,k],np.partition(neg[:,sl],k,axis=1)[:,k]))
        return np.max(np.stack(scores,axis=1),axis=1)
    def first_score(self,y):
        z,h=self.features(y);return self.coherent(np.maximum(z,0),np.maximum(-z,0))/(1+6*h)
    def confirm(self,a,b):
        u,h=self.features(a);v,j=self.features(b)
        return self.coherent(np.maximum(np.minimum(u,v),0),np.maximum(np.minimum(-u,-v),0))/(1+6*np.maximum(h,j))
