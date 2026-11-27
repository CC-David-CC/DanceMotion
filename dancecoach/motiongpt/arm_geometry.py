"""Audit bilateral shoulder-relative elbow residuals at matching physical timestamps."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent/'standing-set'
rows = {}
for rel in ['candidates/stand-261125410','raise-left','raise-right','candidates/open-arms-261125411','candidates/right-wave-261125420']:
    source = np.load(root/rel/'motion.npz')['positions_y_up']
    axis = source[0,2]-source[0,1]
    axis[1] = 0
    axis /= np.linalg.norm(axis)
    up = np.array([0,1,0])
    basis = np.stack([axis,up,-np.cross(up,axis)])
    ts = np.arange(len(source))/20
    trials = {}
    for suffix in ['', '-fit-path']:
        with np.load(root/rel/('standing-controller-50hz-d450'+suffix)/'motion.npz') as sim:
            valid = sim['time_s']<=ts[-1]
            q = sim['positions_y_up'][valid]
            times = sim['time_s'][valid]
        segments = {}
        for name,j in [('upper_arm',16),('forearm',18)]:
            src = (source[:,j+2:j+4]-source[:,j:j+2])@basis.T
            u = np.stack([np.interp(times,ts,c) for c in src.reshape(len(src),6).T],axis=1).reshape(-1,2,3)
            v = q[:,j+2:j+4]-q[:,j:j+2]
            a,b = np.linalg.norm(u,axis=2),np.linalg.norm(v,axis=2)
            total = np.sum((u-v)**2,axis=2)
            length = (a-b)**2
            directional = a*b*np.sum((u/a[:,:,None]-v/b[:,:,None])**2,axis=2)
            np.testing.assert_allclose(total,length+directional,atol=1e-9)
            segments[name]=dict(source_mean_cm=float(100*a.mean()),rig_mean_cm=float(100*b.mean()),
                                length_rmse_cm=float(100*np.sqrt(length.mean())),total_rmse_cm=float(100*np.sqrt(total.mean())),
                                length_share_squared_error=float(length.sum()/total.sum()))
        trials[suffix or 'baseline']=segments
    rows[rel]=trials
(root/'arm-geometry.json').write_text(json.dumps(rows,indent=2)+'\n')
for name,r in rows.items():print(name,r['baseline'])
