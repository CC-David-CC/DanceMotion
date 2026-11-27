"""Compare frozen estimates against the measured trajectory only after both observers finish."""
import hashlib
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
results={}
for take in ('right912small','wave914small'):
    rig=json.loads((here.parent/take/'cameras.json').read_text())
    motion=here.parents[5]/rig['trial']/'motion.npz'
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==rig['motion_sha256']
    pos=np.load(motion)['positions_y_up'][:,20:22][:,:,[0,2,1]]*[1,-1,1]
    for path in sorted((here/take).glob('frozen-*.npz')):
        _,condition,method=path.stem.split('-')
        d=np.load(path); ticks=d['ticks']; truth=pos[ticks]
        by_view={}
        for v,view in enumerate(('front','oblique')):
            c=rig['views'][view]
            ext=np.asarray(c['world_to_camera'])
            m=np.array(c['projection'])@(ext[ticks] if ext.ndim==3 else ext)
            pts=np.concatenate([truth,np.ones((*truth.shape[:2],1))],axis=2)
            clip=pts@m.swapaxes(-1,-2)
            uv=(1+clip[:,:,:2]/clip[:,:,3:4]*[1,-1])*160
            err=np.linalg.norm(uv-d['pixels'][v],axis=2)
            by_view[view]={s:dict(measured=int(np.isfinite(e).sum()),mean_px=float(np.nanmean(e)) if np.isfinite(e).any() else None) for s,e in zip(('left','right'),err.T)}
        metrics={}
        for rule in ('raw','strict'):
            err=100*np.linalg.norm(d[rule]-truth,axis=-1)
            metrics[rule]={}
            for side,errors in [('left',err[:,0]),('right',err[:,1]),('both',err.max(axis=1))]:
                kept=errors[np.isfinite(errors)]
                good=int((kept<=10).sum())
                metrics[rule][side]=dict(within_10cm=good,reported=len(kept),total=len(ticks),
                    passed=bool(len(kept)>=.25*len(ticks) and good>=.9*len(kept)))
        results[f'{take}/{condition}/{method}']=dict(metrics=metrics,pixels=by_view,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if condition=='room':print(take,method,metrics['raw'])
(here/'scores.json').write_text(json.dumps(results,indent=2)+'\n')
