"""Freeze same-tick camera pairs without access to simulator labels."""
import json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
from pair_views import associate,TORSO

def read(p):return json.loads(p.read_text())

def poses(folder=here):
    return {(r['case'],r['tick'],r['view']):[dict(zip(TORSO,[p['points'][i] for i in (5,6,11,12)],strict=True)) for p in r['poses']]
            for r in read(folder/'predictions.json')['rows']}

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,default=here)
    folder=parser.parse_args().folder
    rows=poses(folder)
    result=[]
    for case,source in [('travel','travel/inputs.json'),('orbit','crossing/dense-inputs.json')]:
        shots=read(root/source)
        cams={(r['tick'],r['view']):np.array(r['K'])@np.array(r['extrinsic'])[:3] for r in shots}
        for t in range(101):
            views=['front','orbit']
            pairs=associate(*(rows[case,t,v] for v in views),[cams[t,v] for v in views])
            result.append(dict(case=case,tick=t,pairs=pairs))
    (folder/'pairs.json').write_text(json.dumps(result)+'\n')
