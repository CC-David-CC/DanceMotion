"""Count physical samples once per replay, independently of rendered view count."""
from benchmark import folder, standing, source_id
import json
import numpy as np

high = 'standing-controller-50hz-d450-world-arms2x'
wave = 'standing-controller-50hz-d450'
training = [
    standing/'raise-left/standing-controller',
    standing/'raise-right/standing-controller',
    standing/'held-out-raises/raise-left'/high,
    standing/'raise-right'/high,
    standing/'candidates/raise-left-261125470'/high,
    standing/'candidates/raise-right-261125471'/high,
    standing/'candidates/right-wave-261125453'/wave,
]
test = standing/'candidates/right-wave-261125420'/wave
rows = []
paths = []
for trial in training + [test]:
    with np.load(trial/'motion.npz') as data:
        p = data['positions_y_up']
        wrist = p[:, [20,21]] - p[:, [16,17]]
        paths.append(wrist[:,1])
        rows.append(dict(trial=str(trial.relative_to(standing)),source_id=source_id(trial.parent),
                         role='evaluation' if trial == test else 'training',frames=len(p),
                         peak_height_m=wrist[:,:,1].max(0).tolist(),
                         wrist_xyz_span_m=np.ptp(wrist,axis=0).tolist()))
train = np.concatenate(paths[:-1])
held = paths[-1]
assert rows[-1]['source_id'] not in {r['source_id'] for r in rows[:-1]}
dist = np.linalg.norm(held[:,None]-train[None,:],axis=2).min(1)
summary = dict(training_source_count=len({r['source_id'] for r in rows[:-1]}),
               training_right_peak_m=float(train[:,1].max()),test_right_peak_m=float(held[:,1].max()),
               test_frames_above_training_peak=int((held[:,1]>train[:,1].max()).sum()),
               test_frames=len(held),median_distance_to_nearest_training_wrist_m=float(np.median(dist)),
               worst_distance_to_nearest_training_wrist_m=float(dist.max()))
(folder/'wrist-coverage.json').write_text(json.dumps(dict(summary=summary,trials=rows),indent=2)+'\n')
print(summary)
