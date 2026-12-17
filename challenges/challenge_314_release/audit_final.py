"""Read-only independent check of final evidence. Requires pandas."""
import json,hashlib
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent; src=root/'frozen_gate'; ev=root/'final_evidence'; hashes={}
counts=['tp','fp','fn','tn','artifact_fp','novelty_total','unresolved','control_sensitive','unresolved_novelty','sensitive_novelty']
rows=[]
for d in ['recorded_gate','eels_gate']:
 p=json.loads((ev/d/'protocol.json').read_text()); t=pd.read_csv(ev/d/'trials.csv'); s=pd.read_csv(ev/d/'summary.csv'); keys=['preset','seed','noise','scenario','method']
 assert not t.duplicated(keys).any() and (t[['tp','fp','fn','tn']].sum(axis=1)==128).all() and (t.tp+t.fn==t.novelty_total).all() and (t.reads==224).all()
 assert len(t)==len(p['calls'])*len(p['seeds'])*3*4*2 and (t.groupby(keys[:-1]).size()==2).all()
 assert (t.loc[(t.method=='selective_gate')&~t.control_valid,['tp','fp']]==0).all().all()
 group=['preset','noise','scenario','method'];pd.testing.assert_frame_equal(t.groupby(group)[counts].sum().sort_index(),s.set_index(group)[counts].sort_index(),check_dtype=False)
 for f,h in p['source_sha256'].items():hashes[f]=hashlib.sha256((src/f).read_bytes()).hexdigest()==h
 for (scenario,method),a in t.groupby(['scenario','method']):
  a=a[counts].sum();tp,fp,fn,tn=[int(a[k]) for k in ['tp','fp','fn','tn']];rows.append(dict(mode=d,scenario=scenario,method=method,**a.to_dict(),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),fpr=fp/(fp+tn)))
 print(d,len(t),'rows; reported replay calls',sum(p['calls'].values()))
p=json.loads((ev/'native_recorded/protocol.json').read_text()); a=pd.read_csv(ev/'native_recorded/acquisitions.csv'); b=pd.read_csv(ev/'native_recorded/decisions.csv'); assert list(a.step)==list(range(1,497)) and len(b)==b.position.nunique()==128 and b.state.value_counts().to_dict()==p['states']
assert a.groupby('phase').size().to_dict()=={'calibration_repeat':48,'calibration_scout':128,'noise_check':16,'reference':128,'test_repeat':48,'test_scout':128}
assert set(a.loc[a.phase=='test_scout','position'])==set(b.position)
assert set(a.loc[a.phase=='test_repeat','position'])==set(b.loc[b.state!='unconfirmed','position'])
for f,h in p['source_sha256'].items():hashes[f]=hashlib.sha256((src/f).read_bytes()).hexdigest()==h
assert len(hashes)==9 and all(hashes.values())
pd.testing.assert_frame_equal(pd.DataFrame(rows),pd.read_csv(root/'final_gate_pooled.csv'),check_dtype=False,atol=1e-12)
print('PASS: 1080 rows, 496 native reads, 9 source hashes and pooled metrics')
