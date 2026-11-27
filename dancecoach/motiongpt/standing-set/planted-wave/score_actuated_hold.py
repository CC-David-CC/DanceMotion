"""Compare the realized longer-first experiment to its original controller runs."""
import hashlib
import json
from pathlib import Path
import numpy as np
from count_observed_waves import count

here=Path(__file__).resolve().parent
root=here.parents[1]
folder=here/'composed-held-first'
report=json.loads((folder/'results.json').read_text())
baseline=json.loads((here/'composed-half-speed/results.json').read_text())
hold=report['target_hold']
with np.load(folder/'motion.npz') as archive:
    target=archive['positions_y_up']
lo,hi=[round(t*20) for t in (hold['start_s'],hold['start_s']+hold['extra_s'])]
assert np.all(target[lo:hi+1]==target[lo])
def crossings(pose):
    world=pose[:,[16,17,19,21],:][:,:,[0,2,1]].copy()
    world[:,:,1]*=-1
    events=count(world)
    durations=[round(1000*(r['crossing_s'][1]-r['crossing_s'][0])) for r in events['repetitions']]
    return dict(crossings_s=events['crossings'],durations_ms=durations)
rows=[]
for row,old in zip(report['trials'],baseline['trials'],strict=True):
    assert row['build']==old['build'] and row['rig_sha256']==old['rig_sha256']
    trial=root/row['trial']
    with np.load(trial/'motion.npz') as a:
        pose=a['positions_y_up']
        # Target interpolation consumes simulator time; use actual sample times for hold drift.
        selected=(a['time_s']>=hold['start_s']-1e-9)&(a['time_s']<=hold['start_s']+hold['extra_s']+1e-9)
        wrist=(pose[:,21]-pose[:,17])[selected]
        drift=np.linalg.norm(wrist-wrist[0],axis=1)
        held=crossings(pose)
    with np.load(root/old['trial']/'motion.npz') as a:
        previous=crossings(a['positions_y_up'])
    rows.append(dict(build=row['build'],previous=previous,held=held,sole_only_frames=row['sole_only_frames'],
                     frames=row['frames'],hold_wrist_shoulder_max_change_mm=float(1000*drift.max()),
                     max_shoe_landmark_displacement_mm=max(m['peak_mm'] for m in row['shoe_landmarks'].values()),
                     rig_sha256=row['rig_sha256'],motion_sha256=hashlib.sha256((trial/'motion.npz').read_bytes()).hexdigest()))
result=dict(hold=hold,reference='Fixed 8 cm shoulder-relative lateral threshold, consecutive right-wrist-above-elbow samples. Crossing times use the 50 Hz video clock.',trials=rows)
print(json.dumps(result,indent=2))
(root.parent/'site/6/actuated-first-hold.json').write_text(json.dumps(result,indent=2)+'\n')
