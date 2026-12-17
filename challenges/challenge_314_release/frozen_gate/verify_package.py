from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
m=json.loads((root/'SHA256.json').read_text())
for f,h in m.items():
    p=root/f
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise SystemExit('Integrity failure: '+f)
print('Verified',len(m),'payload files')
