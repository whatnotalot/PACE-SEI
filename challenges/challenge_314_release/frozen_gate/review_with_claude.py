"""Explicitly opt-in review of the allowlisted author-created challenge extension.
No raw data, environment files, team source, credentials, or unrelated research included.
"""
import argparse,getpass,json,os,urllib.request,urllib.error
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--authorize-code-review',action='store_true');p.add_argument('--model',required=True);p.add_argument('--out',type=Path,default=Path('claude_gate_review.json'));a=p.parse_args()
if not a.authorize_code_review:p.error('Explicit authorization required to transmit extension source and aggregate metrics.')
if a.out.exists() or a.out.with_suffix('.md').exists():p.error('choose a new output filename')
root=Path(__file__).resolve().parent
allow=['README.md','REVIEW_PROMPT.md','corroboration.py','validate_gate.py','native_demo.py','test_gate.py','novelty_qc.py','calibrated_qc.py','mock_gate/protocol.json','mock_gate/summary.csv','frozen_audit/README.md','frozen_audit/pooled_metrics.csv','frozen_audit/per_dataset_metrics.csv']
prompt='\n\n'.join('--- '+f+' ---\n'+(root/f).read_text(encoding='utf-8') for f in allow)
print('Will send only',len(allow),'allowlisted files; no raw datasets or external repository source.')
key=(os.environ.get('ANTHROPIC_API_KEY') or getpass.getpass('Claude API key (hidden): ')).strip()
if not key:raise SystemExit('empty API key')
body={'model':a.model,'max_tokens':12000,'messages':[{'role':'user','content':prompt}]}
req=urllib.request.Request('https://api.anthropic.com/v1/messages',data=json.dumps(body).encode(),headers={'x-api-key':key,'anthropic-version':'2023-06-01','content-type':'application/json'},method='POST')
try:
    with urllib.request.urlopen(req,timeout=300) as response:result=json.load(response)
except urllib.error.HTTPError as e:raise SystemExit(f'API HTTP {e.code}; no automatic retry') from None
except Exception as e:raise SystemExit(f'API request ended with {type(e).__name__}; no automatic retry') from None
written='\n'.join(b.get('text','') for b in result.get('content',[]) if b.get('type')=='text')
a.out.write_text(json.dumps({'model':result.get('model'),'usage':result.get('usage'),'stop_reason':result.get('stop_reason'),'review':written},indent=2),encoding='utf-8')
if not written.strip():raise SystemExit('No written review returned; no automatic retry')
a.out.with_suffix('.md').write_text(written,encoding='utf-8');print('Review saved',a.out,'usage:',result.get('usage'))
