"""Evaluate browser exports after their extraction; distinguish clicked and propagated estimates."""
from pathlib import Path
import json
import hashlib
import numpy as np

here=Path(__file__).resolve().parent
result={}
for take in ('right912small','wave914small'):
    rig=json.loads((here.parents[1]/take/'cameras.json').read_text())
    src=here.parents[6]/rig['trial']/'motion.npz'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==rig['motion_sha256']
    positions=np.load(src)['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
    mat=np.asarray(rig['views']['front']['world_to_camera'])
    truth=(positions@mat[:3,:3].T+mat[:3,3])*[1,-1,-1]
    for policy in ('at_loss','every_second','at_loss-full'):
        path=here/f'{take}-{policy}.json'
        rows=json.loads(path.read_text())['observations']
        scores={}
        for method in ('reviewer selection','RGB optical flow'):
            subset=[r for r in rows if r['method']==method]
            errors=[(r['tick'],float(np.linalg.norm(np.asarray(r['xyz_front_camera_mm'])/10-truth[r['tick']]*100))) for r in subset if r['xyz_front_camera_mm'] is not None]
            scores[method]=dict(attempts=len(subset),reported=len(errors),within_10cm=sum(e<=10 for t,e in errors),
                                first_over_10cm_s=next((t/50 for t,e in errors if e>10),None),max_cm=max((e for t,e in errors),default=None))
        first_interrupt=next((r['tick'] for r in rows if r['tick']>0 and r['method']!='RGB optical flow'),len(truth))
        initial=[r for r in rows if 0<r['tick']<first_interrupt and r['xyz_front_camera_mm'] is not None]
        correct=sum(float(np.linalg.norm(np.asarray(r['xyz_front_camera_mm'])/10-truth[r['tick']]*100))<=10 for r in initial)
        result[f'{take}/{policy}']=dict(initial_contiguous=dict(until_s=first_interrupt/50,propagated=len(initial),within_10cm=correct),scores=scores,total=len(truth[::10]),skipped=sum(r['method']=='reviewer skipped unclear sample' for r in rows),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
print(json.dumps(result,indent=2));(here/'scores.json').write_text(json.dumps(result,indent=2)+'\n')
