import csv, json, hashlib, zipfile, pathlib, shutil
from collections import Counter
import pandas as pd
import numpy as np
out=pathlib.Path(__file__).resolve().parent; src=out/'source'
methods=['random_confirm','novelty_only','qc_active','qc_v2','qc_spatial']; metrics=['tp','fp','fn','tn','artifact_fp','novelty_total']; audit={}; results=[]; dataset=[]; noise=[]
def summarize(d,keys):
 a=d.groupby(keys,as_index=False)[metrics].sum();t,f,n,z=(a[k] for k in ['tp','fp','fn','tn']);a['precision']=t/(t+f).clip(lower=1);a['recall']=t/(t+n);a['f1']=2*t/(2*t+f+n);a['fpr']=f/(f+z);a['artifact_accept_rate']=a.artifact_fp/a.novelty_total;return a
for family,folder in [('mexpsimu','recorded_results'),('EELS','eels_results')]:
  p=out/'evidence'/folder
  d=pd.read_csv(p/'trials.csv');proto=json.loads((p/'protocol.json').read_text()); keys=['preset','seed','noise','scenario'];assert not d.duplicated(keys+['method']).any();assert all(set(g.method)==set(methods) for _,g in d.groupby(keys));assert (d.reads==176).all() and (d.reference_reads==128).all();assert ((d.tp+d.fn==16)&(d.fp+d.tn==112)&(d.artifact_fp<=d.fp)&(d.artifact_fp<=16)&(d.novelty_total==16)).all();assert (d[metrics]>=0).all().all();assert np.isfinite(d.threshold).all();assert (d.groupby(keys).cal_blocks.nunique()==1).all()
  s=summarize(d,['preset','noise','scenario','method']);old=pd.read_csv(p/'summary.csv');m=s.merge(old,on=['preset','noise','scenario','method'],suffixes=('_new','_old'),validate='one_to_one');assert len(m)==len(s)==len(old);diff=max(float(np.max(abs(m[k+'_new']-m[k+'_old']))) for k in metrics+['precision','recall','f1','fpr','artifact_accept_rate']);assert diff<1e-12
  checked={f:hashlib.sha256((src/f).read_bytes()).hexdigest()==h for f,h in proto['source_sha256'].items() if (src/f).is_file()};assert all(checked.values());
  audit[family]={'rows':len(d),'matched_conditions':d.groupby(keys).ngroups,'dataset_seed_pairs':d.groupby(['preset','seed']).ngroups,'summary_rows':len(s),'summary_max_abs_diff':diff,'source_hash_checks':checked,'source_hash_not_locally_checked':[f for f in proto['source_sha256'] if f not in checked],'calibration_blocks':sorted(d.cal_blocks.unique().tolist()),'reference_reads_per_seed':128,'scout_and_repeat_per_arm':176}
  for arr,group in [(results,['scenario','method']),(dataset,['preset','scenario','method']),(noise,['noise','scenario','method'])]:
   a=summarize(d,group);a.insert(0,'family',family);arr.append(a)
for a,n in [(results,'pooled_metrics.csv'),(dataset,'per_dataset_metrics.csv'),(noise,'per_noise_metrics.csv')]:pd.concat(a,ignore_index=True).to_csv(out/n,index=False)
(out/'audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
