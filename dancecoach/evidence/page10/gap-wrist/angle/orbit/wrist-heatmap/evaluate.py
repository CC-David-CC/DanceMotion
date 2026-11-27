"""Score the frozen observer on the development waves and the distinct right raise."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results-dir',type=Path,default=here)
folder=parser.parse_args().results_dir
root=here.parents[5]
summary={}
for path in sorted(folder.glob('decisions-*.json')):
    _,seed,shirt=path.stem.split('-')
    candidates=root/'motiongpt/standing-set/candidates'
    trial=(candidates/'raise-left-261125470/standing-controller-50hz-d450-world-arms2x' if seed=='470' else
           candidates/'raise-right-261125471/standing-controller-50hz-d450-world-arms2x' if seed=='471' else
           candidates/f'right-wave-261125{seed}/standing-controller-50hz-d450')
    cameras=json.loads((here.parent/seed/'cameras.json').read_text())
    if 'trial' in cameras:trial=root/cameras['trial']
    side='left' if seed=='470' or seed.startswith('left') else 'right'
    motion=trial/'motion.npz'
    assert cameras['motion_sha256']==hashlib.sha256(motion.read_bytes()).hexdigest()
    with np.load(motion) as m:wrist=m['positions_y_up'][:,20 if side=='left' else 21][:,[0,2,1]]*[1,-1,1]
    truth=[]
    for view in ('front','oblique'):
        c=cameras['views'][view];mat=np.array(c['projection'])@np.asarray(c['world_to_camera'])
        q=(mat@np.c_[wrist,np.ones(len(wrist))][:,:,None])[:,:,0]
        truth.append((1+q[:,:2]/q[:,3,None]*[1,-1])*160)
    rows=json.loads(path.read_text())['rows']
    assert len(rows)==len(wrist)
    pixels=np.array([r['pixels'] for r in rows]).transpose(1,0,2)
    px_error=np.linalg.norm(pixels-np.asarray(truth),axis=2).mean(axis=1)
    base=here.parent/seed/shirt/'scored.json'
    if base.exists():
        prev=[r for r in json.loads(base.read_text()) if r['method']=='kernel']
        base_px=np.array([r['pixels'] for r in prev]).transpose(1,0,2)
        baseline=np.linalg.norm(base_px-np.asarray(truth),axis=2).mean(axis=1).tolist()
    else:baseline=None
    for rule in ('raw','3px','1px-5cm'):
        kept=[r for r in rows if rule in r['accepted']]
        errors=np.array([100*np.linalg.norm(wrist[r['tick']]-r['world_m']) for r in kept])
        good=int((errors<=10).sum())
        summary[f'{seed}/{shirt}/{rule}']=dict(side=side,samples=len(rows),accepted=len(kept),within_10cm=good,
            passed=bool(len(kept)>=len(rows)*.25 and good>=.9*len(kept)),mean_cm=float(errors.mean()) if len(errors) else None,
            p95_cm=float(np.percentile(errors,95)) if len(errors) else None,mean_px=px_error.tolist(),baseline_px=baseline)
(folder/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
for key,r in summary.items():
    if key.endswith('/raw') or key.endswith('/1px-5cm'):print(key,r['within_10cm'],r['accepted'],r['samples'],round(r['mean_cm'] or 0,1),r['passed'],r['mean_px'])
