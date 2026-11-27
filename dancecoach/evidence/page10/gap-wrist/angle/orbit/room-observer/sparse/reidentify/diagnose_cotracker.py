"""Compare frozen per-camera points with projected truth to locate stereo failures."""
from pathlib import Path
import json
import numpy as np

here=Path(__file__).resolve().parent
result={}
for take in json.loads((here/'protocol.json').read_text())['clips']:
    cameras=json.loads((here.parents[2]/take/'cameras.json').read_text())
    rig=json.loads((here.parents[7]/'site/10/wrist-track'/take/'rig.json').read_text())
    joints=np.load(here.parents[7]/cameras['trial']/'motion.npz')['positions_y_up']
    for hz,folder in [(5,here),(25,here/'25hz')]:
        views=json.loads((folder/f'{take}-tracks.json').read_text())['views']
        for view,k in zip(('front','oblique'),rig['k']):
            track=views[view]
            ticks=np.array([r['tick'] for r in rig['rows'][1:]])
            indices=[track['ticks'].index(t) for t in ticks]
            visible=np.array(track['visible'])[indices]
            pred=np.array(track['pixels'])[indices]
            ext=np.array(cameras['views'][view]['world_to_camera'])
            right=joints[ticks,21][:,[0,2,1]]*[1,-1,1]
            matrices=ext[ticks] if ext.ndim==3 else np.broadcast_to(ext,(len(ticks),4,4))
            cam=(np.einsum('tij,tj->ti',matrices[:,:3,:3],right)+matrices[:,:3,3])*[1,-1,-1]
            pix=cam@np.array(k).T
            err=np.linalg.norm(pred-pix[:,:2]/pix[:,2:],axis=1)
            result[f'{take}/{hz}/{view}']=dict(visible=int(visible.sum()),median_visible_px=float(np.median(err[visible])) if visible.any() else None,
                within_5px_visible=int((visible & (err<=5)).sum()),sample_count=len(ticks))
(here/'per-view-diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
