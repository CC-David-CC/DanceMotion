"""Compare horizontal wrist reversals while the wrist is above its shoulder."""
import json
import numpy as np
from benchmark import folder, standing
import sys
sys.path.insert(0,str(standing.parent))
from run_standing_suite import wave_counts

report = {}
for seed in (261125420,261125451):
    trial = standing/f'candidates/right-wave-{seed}/standing-controller-50hz-d450'
    with np.load(trial/'motion.npz') as data:
        truth = data['positions_y_up'][:,[16,17,20,21]][:,:,[0,2,1]].copy()
        truth[:,:,1] *= -1
    rows = {}
    for model in ('simulation','four-sources','five-sources','eight-sources'):
        if model == 'simulation':
            xyz = truth
        else:
            with np.load(trial/f'{model}-wave-evaluation.npz') as data:
                xyz = data['xyz_blender_m']
        lateral = xyz[0,1]-xyz[0,0]
        lateral[2] = 0
        lateral /= np.linalg.norm(lateral)
        arm = xyz[:,3]-xyz[:,1]
        raised = arm[:,2]>0
        rows[model] = dict(above_shoulder_samples=int(raised.sum()),
                           half_excursions_by_raised_interval=wave_counts(arm@lateral,raised))
    report[seed] = rows
print(report)
(folder/'wave-cycle-transfer.json').write_text(json.dumps(report,indent=2)+'\n')
