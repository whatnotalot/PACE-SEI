"""Challenge 3.14 prototype: active confirmation of spectral novelty, not a hardware controller."""
import argparse,csv,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_fscore_support,average_precision_score

# Every synthetic scene is generated independently. Truth is used ONLY in evaluation.
def scene(seed,n=32,bands=128):
    r=np.random.default_rng(seed); x=np.linspace(0,1,bands); yy,xx=np.mgrid[:n,:n]
    g=lambda c,w:np.exp(-.5*((x-c)/w)**2)
    base=1+.8*g(.25,.075)+.55*g(.72,.1)
    modes=np.stack([g(.25,.075),g(.72,.1),x-.5])
    coef=np.stack([.10*np.sin(xx/5+ r.uniform(0,6)),.10*np.cos(yy/6+r.uniform(0,6)),.05*np.sin((xx+yy)/8)])
    cube=base+np.einsum('khw,kb->hwb',coef,modes)
    truth=np.zeros((n,n),bool)
    for j in range(3):
        cy,cx=r.integers(4,n-4,2); mask=(yy-cy)**2+(xx-cx)**2<=r.integers(2,5)**2
        truth|=mask; cube[mask]+=r.uniform(.18,.36)*g(r.uniform(.42,.58),r.uniform(.035,.065))
    # Persistent instrumental band artifact deliberately indistinguishable by repeat alone.
    bad=(xx==r.integers(n)) | (yy==r.integers(n)); bad &= ~truth
    cube[bad]+= .5*g(.88,.009)
    return cube,truth,bad

def observe(cube,idx,noise,seed,rep):
    # independent noisy reads, same random draws for matched arms at same position/read index
    r=np.random.default_rng(np.random.SeedSequence([seed,int(idx),rep])); y=cube.reshape(-1,cube.shape[-1])[idx].copy()
    y+=r.normal(0,noise,y.shape)
    if r.random()<.14:
        for k in r.choice(len(y),size=2,replace=False): y[k]+=r.choice([-1,1])*r.uniform(.6,1.5)
    return y

class Detector:
    def fit(self,reference):
        self.pca=PCA(n_components=min(3,len(reference)-1),svd_solver='full').fit(reference)
        return self
    def scores(self,y,noise):
        y=np.atleast_2d(y); resid=y-self.pca.inverse_transform(self.pca.transform(y))
        smooth=gaussian_filter1d(resid,2,axis=-1)
        broad=np.sqrt(np.mean(smooth**2,axis=1)); rough=np.sqrt(np.mean((resid-smooth)**2,axis=1))
        # subtract approximate smoothed Gaussian variance floor, not a likelihood
        broad=np.sqrt(np.maximum(broad*broad-noise*noise*.14,0)); rough=np.sqrt(np.maximum(rough*rough-noise*noise*.8,0))
        raw=np.sqrt(np.mean(resid**2,axis=1)); qc=broad/(1+12*rough)
        return raw,qc,rough,smooth

def train_reference():
    rng=np.random.default_rng(114); rows=[]
    for s in range(6):
        c,t,b=scene(s); a=c[~t&~b]; rows.append(a[rng.choice(len(a),120,replace=False)])
    return Detector().fit(np.concatenate(rows))

def evaluate(cube,truth,artifact,noise,seed,det,method,scout=128,confirm=48):
    n=cube.shape[0]*cube.shape[1]; rng=np.random.default_rng(seed+100000)
    ids=rng.choice(n,scout,replace=False); first=np.array([observe(cube,i,noise,seed,0) for i in ids]); raw,qc,rough,sm=det.scores(first,noise)
    if method=='random_confirm': sel=rng.choice(scout,confirm,replace=False)
    elif method=='novelty_only': sel=np.argsort(raw)[-confirm:]
    elif method=='qc_active': sel=np.argsort(qc)[-confirm:]
    else: raise ValueError(method)
    second=np.array([observe(cube,ids[i],noise,seed,1) for i in sel]); raw2,qc2,rough2,sm2=det.scores(second,noise)
    if method=='novelty_only': score=np.minimum(raw[sel],raw2); pred=score>.08
    else:
        # Agreement of broad spectral residual across independent reads; abstain for rough artifacts.
        agree=np.sum(sm[sel]*sm2,axis=1)/(np.linalg.norm(sm[sel],axis=1)*np.linalg.norm(sm2,axis=1)+1e-12)
        score=np.minimum(qc[sel],qc2)*np.clip(agree,0,1); pred=(score>.025)&(np.maximum(rough[sel],rough2)<.11)
    y=truth.ravel()[ids]; final=np.zeros(scout,bool); final[sel]=pred
    # Non-selected points remain unconfirmed, not negatives in real use; recall denominator includes all scout positives.
    tp=int((final&y).sum()); fp=int((final&~y).sum()); fn=int((~final&y).sum())
    return dict(seed=seed,noise=noise,method=method,reads=scout+confirm,scout=scout,confirmed_candidates=confirm,novelty_in_scout=int(y.sum()),novelty_total=int(truth.sum()),tp=tp,fp=fp,fn=fn,artifact_false_positives=int((final&artifact.ravel()[ids]).sum()),precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),scene_recall=tp/max(int(truth.sum()),1)), (ids,sel,final,score)

def write_csv(p,rows):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results');p.add_argument('--seeds',nargs='+',type=int,default=list(range(100,120)));a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    det=train_reference();rows=[];start=time.perf_counter()
    for seed in a.seeds:
        if seed<100:raise ValueError('test seeds must be >=100')
        c,t,b=scene(seed)
        for noise in [.03,.08,.16]:
            for method in ['random_confirm','novelty_only','qc_active']:
                row,_=evaluate(c,t,b,noise,seed,det,method);rows.append(row)
    write_csv(out/'trials.csv',rows);summary=[]
    for noise in [.03,.08,.16]:
        for method in ['random_confirm','novelty_only','qc_active']:
            r=[x for x in rows if x['noise']==noise and x['method']==method]; tp=sum(x['tp'] for x in r);fp=sum(x['fp'] for x in r);fn=sum(x['fn'] for x in r)
            summary.append(dict(noise=noise,method=method,runs=len(r),reads_per_run=176,tp=tp,fp=fp,fn=fn,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),scene_recall=tp/sum(x['novelty_total'] for x in r),artifact_fp=sum(x['artifact_false_positives'] for x in r)))
    write_csv(out/'summary.csv',summary);print(json.dumps(summary,indent=2));
    (out/'protocol.json').write_text(json.dumps(dict(scope='synthetic constructed hyperspectral test; not official data or actual physical labels',reference_seeds=list(range(6)),test_seeds=a.seeds,noise_units='arbitrary spectral intensity SD',scout=128,confirm=48,thresholds='heuristic fixed for this run; not independently tuned',seconds=time.perf_counter()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    # fixed illustrative example, not cherry-picked by performance
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    c,t,b=scene(a.seeds[0]);row,(ids,sel,final,score)=evaluate(c,t,b,.08,a.seeds[0],det,'qc_active');fig,ax=plt.subplots(1,3,figsize=(10,3.2));ax[0].imshow(t,cmap='Greens');ax[0].set_title('Synthetic novelty truth');ax[1].imshow(b,cmap='Oranges');ax[1].set_title('Persistent artifact truth');ax[2].imshow(c.mean(-1),cmap='gray'); yy,xx=np.unravel_index(ids,c.shape[:2]);ax[2].scatter(xx,yy,s=5,c='white',alpha=.55);ax[2].scatter(xx[sel],yy[sel],s=15,facecolors='none',edgecolors='orange');ax[2].scatter(xx[final],yy[final],s=24,c='lime',marker='+');ax[2].set_title('Scout / repeat / confirmed');
    for z in ax:z.set_axis_off()
    fig.tight_layout();fig.savefig(out/'example.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
