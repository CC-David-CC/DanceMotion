"""Compare causal wrist smoothing windows at the existing 50 Hz observer cadence."""
import json
import sys
import numpy as np
from benchmark import folder, standing

sys.path.insert(0,str(standing.parent))
from run_standing_suite import wave_counts

rows = {}
for seed in (261125420, 261125451):
    trial = standing/f'candidates/right-wave-{seed}/standing-controller-50hz-d450'
    with np.load(trial/'eight-sources-wave-evaluation.npz') as data:
        xyz = data['xyz_blender_m']
    lateral = xyz[0,1]-xyz[0,0]
    lateral[2] = 0
    lateral /= np.linalg.norm(lateral)
    arm = xyz[:,3]-xyz[:,1]
    times = np.load(trial/'motion.npz')['time_s']
    results = {}
    for size in (1,3,5,7,9):
        smoothed = np.array([arm[max(0,i-size+1):i+1].mean(0) for i in range(len(arm))])
        high = smoothed[:,2]>0
        results[size] = dict(counts=wave_counts(smoothed@lateral,high),
                             peak_s=float(times[smoothed[:,2].argmax()]),
                             onset_s=float(times[np.flatnonzero(high)[0]]))
    rows[seed] = results
print(rows)
(folder/'wave-filter.json').write_text(json.dumps(rows,indent=2)+'\n')
