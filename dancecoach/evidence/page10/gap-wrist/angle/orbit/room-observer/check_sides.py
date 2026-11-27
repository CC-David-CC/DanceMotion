"""Diagnostic after scoring: measure distance to own and opposite projected wrist."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
report={}
for take in ('right912small','wave914small'):
    rig=json.loads((here.parent/take/'cameras.json').read_text())
    truth=np.load(here.parents[5]/rig['trial']/'motion.npz')['positions_y_up'][:,20:22][:,:,[0,2,1]]*[1,-1,1]
    est=np.load(here/take/'frozen-room-lite.npz')
    ticks=est['ticks']
    for v,view in enumerate(('front','oblique')):
        c=rig['views'][view];ext=np.asarray(c['world_to_camera'])
        m=np.array(c['projection'])@(ext[ticks] if ext.ndim==3 else ext)
        points=np.concatenate([truth[ticks],np.ones((len(ticks),2,1))],axis=-1)
        q=points@m.swapaxes(-1,-2)
        targets=(1+q[:,:,:2]/q[:,:,3:4]*[1,-1])*160
        pred=est['pixels'][v]
        own=np.linalg.norm(pred-targets,axis=-1)
        other=np.linalg.norm(pred-targets[:,::-1],axis=-1)
        report[f'{take}/{view}']=dict(reported=int(np.isfinite(own).sum()),nearer_opposite=int((other<own).sum()),
            mean_own_px=float(np.nanmean(own)),mean_opposite_px=float(np.nanmean(other)))
(here/'side-diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
