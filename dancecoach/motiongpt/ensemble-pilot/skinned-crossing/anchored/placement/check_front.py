"""Align the retained local capture with the byte-identical primary stream used by the observer."""
from pathlib import Path
import json,hashlib,os
here=Path(__file__).resolve().parent
for case in ('wave','stand'):
    folder=here/case;source=here.parent/case
    original={r['tick']:r for r in json.loads((source/'capture.json').read_text()) if r['view']=='front'}
    report=json.loads((folder/'capture.json').read_text())
    for i,row in enumerate(report):
        if row['view']!='front':continue
        t=row['tick'];name=f'{t:04d}.png'
        old=source/'front'/name;new=folder/'front'/name
        assert hashlib.sha256(old.read_bytes()).hexdigest()==original[t]['sha256']
        if not os.path.samefile(old,new):
            tmp=new.with_suffix('.link')
            os.link(old,tmp)
            os.replace(tmp,new)
        report[i]=original[t]
    (folder/'capture.json').write_text(json.dumps(report))
