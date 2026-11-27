"""Select a generated standing guide with both arms down and wrist clearance from either thigh."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def select():
    rows=[]
    for bank in ('dart-upright-61','dart-native-60','dart-phased-60'):
        screen=json.loads((HERE/bank/'action-check.json').read_text())
        for row in screen['rows']:
            if row['action']!='stand' or not row['source_pass']:
                continue
            path=HERE/row['source']/'motion.npz'
            with np.load(path) as f:
                pose=f['positions_y_up'].astype(float)
            hips,knees=pose[:,1:3],pose[:,4:6]
            shoulders,elbows,wrists=pose[:,16:18],pose[:,18:20],pose[:,20:22]
            legs=knees-hips
            along=np.clip(((wrists-hips)*legs).sum(-1)/(legs*legs).sum(-1),0,1)
            clearance=np.linalg.norm(wrists-hips-along[:,:,None]*legs,axis=-1).min()
            down=np.all(wrists[:,:,1]<elbows[:,:,1]) and np.all(elbows[:,:,1]<shoulders[:,:,1])
            rows.append(dict(path=str(path.relative_to(HERE)),sha256=sha256(path.read_bytes()).hexdigest(),
                             both_arms_down=bool(down),minimum_wrist_to_thigh_axis_m=float(clearance)))
    best=max((r for r in rows if r['both_arms_down']),key=lambda r:r['minimum_wrist_to_thigh_axis_m'])
    (HERE/'dart-stand-guide-check.json').write_text(json.dumps(dict(selected=best,rows=rows),indent=2)+'\n')
    print(best['path'])


if __name__=='__main__':
    select()
