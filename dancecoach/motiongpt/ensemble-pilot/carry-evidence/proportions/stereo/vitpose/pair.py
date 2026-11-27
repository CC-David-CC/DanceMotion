"""Freeze geometric associations using original calibration and either set of torso pixels."""
from pathlib import Path
import json,sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[3]
sys.path.insert(0,str(root))
from pair_views import TORSO,associate

def torsos(row):
    return [dict(zip(TORSO,[p['points'][j] for j in (5,6,11,12)],strict=True)) for p in row['poses']]

if __name__=='__main__':
    new={(r['case'],r['tick'],r['view']):torsos(r) for r in json.loads((here/'predictions.json').read_text())['rows']}
    out=[]
    for case,source in [('travel','travel/inputs.json'),('orbit','crossing/dense-inputs.json')]:
        shots={(r['tick'],r['view']):r for r in json.loads((root/source).read_text())}
        for t in range(101):
            views=[shots[t,v] for v in ['front','orbit']]
            cameras=[np.array(s['K'])@np.array(s['extrinsic'])[:3] for s in views]
            old=[s['poses'] for s in views]
            updated=[new[case,t,s['view']] for s in views]
            assert list(map(len,old))==list(map(len,updated))
            out.append(dict(case=case,tick=t,original=associate(*old,cameras),vitpose=associate(*updated,cameras)))
    (here/'pairs.json').write_text(json.dumps(out)+'\n')
