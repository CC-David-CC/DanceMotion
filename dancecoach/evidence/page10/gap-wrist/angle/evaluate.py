"""Score against the same MuJoCo positions projected into the two camera rigs."""
import json
import hashlib
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[3]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

run=json.loads((here/'run.json').read_text())
assert run['predictions']==digest(here/'predictions.npz')
results={};labels={}
with np.load(here/'predictions.npz') as predictions:
    for seed in (420,451):
        trial=root/f'motiongpt/standing-set/candidates/right-wave-261125{seed}/standing-controller-50hz-d450'
        old=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
        capture=json.loads((here/str(seed)/'cameras.json').read_text())
        assert capture['motion_sha256']==digest(trial/'motion.npz')
        with np.load(trial/'motion.npz') as m:
            world=m['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]]*[1,-1,1]
        for rig,cameras in [('old',old),('new',capture['views'])]:
            for view,c in cameras.items():
                mat=np.asarray(c['projection'])@c['world_to_camera']
                clip=world@mat[:,:3].T+mat[:,3]
                assert np.all(clip[:,:,3]>0)
                xy=(1+clip[:,:,:2]/clip[:,:,3,None]*[1,-1])*160
                if rig=='old':
                    assert np.max(abs(xy-np.asarray(c['pixels'])[:,[17,19,21]]))<.001
                target=xy[::10]
                assert np.all((target>=0)&(target<320))
                truth=np.sign(target[:,0,1]-target[:,2,1])
                key=f'{seed}_{rig}_{view}'
                labels[key]=target
                for method in ('kernel','flipped','lite'):
                    p=predictions[key+'_'+method]
                    valid=np.isfinite(p).all(axis=(1,2)) & ((p>=0)&(p<320)).all(axis=(1,2)) & (np.linalg.norm(np.diff(p,axis=1),axis=2).min(axis=1)>=2)
                    calls=np.where(valid,np.sign(p[:,0,1]-p[:,2,1]),0)
                    errors=np.linalg.norm(p[valid,2]-target[valid,2],axis=1)
                    results[key+'_'+method]=dict(frames=len(p),reported=int(valid.sum()),correct=int((calls==truth).sum()),
                        above=int((truth>0).sum()),called_above=int((calls>0).sum()),correct_above=int(((calls>0)&(truth>0)).sum()),
                        wrist_mean_px=float(errors.mean()) if len(errors) else None,wrist_p95_px=float(np.percentile(errors,95)) if len(errors) else None)
np.savez_compressed(here/'targets.npz',**labels)
(here/'results.json').write_text(json.dumps(dict(run=run,metrics=results),indent=2)+'\n')
for k,r in results.items():
    if 'oblique' in k or k.endswith('front_kernel'):print(k,*[r[f] for f in ('correct','reported','frames','above','called_above','correct_above')],round(r['wrist_mean_px'] or 0,1))
