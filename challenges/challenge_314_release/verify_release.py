from pathlib import Path
import json,hashlib
r=Path(__file__).resolve().parent
m=json.loads((r/'RELEASE_SHA256.json').read_text())
for name,expected in m.items():
 p=r/name
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise SystemExit('Integrity failure: '+name)
print('Verified',len(m),'release payload files')
