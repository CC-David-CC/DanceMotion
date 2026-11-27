"""Compare lumbar pressure feedback to the unchanged standing controller."""
import json
import hashlib
import numpy as np

from hold_timing import BANK, SIDES, compare
from raise_labels import contact_events

base = 'standing-controller-50hz-d450-world-arms2x'

def relative_heights(p):
    upper = p[:,18:20]-p[:,16:18]
    lower = p[:,20:22]-p[:,18:20]
    return (upper+lower)[:,:,1]/(np.linalg.norm(upper,axis=2)+np.linalg.norm(lower,axis=2))

rows = []
for source in json.loads((BANK/'inventory.json').read_text()):
    if source['duplicate_of']:
        continue
    folder = BANK/f"clearance-{source['seed']}"
    trial = {k:source[k] for k in ('seed','split','side')}
    with np.load(folder/'motion.npz') as data:
        target = relative_heights(data['positions_y_up'])
    native_fps = json.loads((folder/'generation.json').read_text())['fps']
    native_clock = np.arange(len(target))/native_fps
    reference = json.loads((folder/base/'report.json').read_text())
    for name, controller in [('baseline',base),('velocity',base+'-arm-velocity'), ('pressure_lean',base+'-support-lean'), ('combined',base+'-arm-velocity-support-lean')]:
        path = folder/controller/'motion.npz'
        report = json.loads((path.parent/'report.json').read_text())
        assert all(reference[k]==report[k] for k in ('rig_sha256','target_sha256','steps','mujoco','capture_hz'))
        with np.load(path) as data:
            clock = data['time_s']
            heights = relative_heights(data['positions_y_up'])
            mask = (clock>=0)&(clock<=native_clock[-1])
            aligned = np.column_stack([np.interp(clock[mask],native_clock,v) for v in target.T])
            rms = np.sqrt(np.mean((heights[mask]-aligned)**2,axis=0))
            result = dict(**contact_events(data),minimum_root_m=report['root_height_min_m'],
                          max_toe_drift_m=report['peak_toe_horizontal_displacement_from_first_sample_m'],
                          rms_height_error_arm_lengths=dict(zip(SIDES,rms.tolist())),
                          trajectory_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        result['hold_disagreement_s']={}
        for side in SIDES:
            score = compare(folder,side,controller)
            result['hold_disagreement_s'][side]=round(score['target_only_s']+score['replay_only_s'],3)
        trial[name]=result
    rows.append(trial)
(BANK/'pressure-lean-results.json').write_text(json.dumps(rows,indent=2)+'\n')
