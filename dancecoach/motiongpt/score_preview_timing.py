"""Compare shoulder crossings on the original clock in the 60 ms preview experiment."""
import argparse
import json
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent


def crossings(row):
    folder=root/row['trial']
    with np.load(folder.parent/'motion.npz') as archive:
        source=archive['positions_y_up']
    fps=json.loads((folder.parent/'generation.json').read_text())['fps']
    source_times=np.arange(len(source))/fps
    shoulder=16 if row['skill']=='raise-left' else 17
    joints=[shoulder,shoulder+2,shoulder+4]
    with np.load(folder/'motion.npz') as archive:
        valid=archive['time_s']<=source_times[-1]
        times=archive['time_s'][valid]
        arm=archive['positions_y_up'][valid][:,joints]
    coordinates=source[:,joints].reshape(len(source),9)
    interpolated=np.stack([np.interp(times,source_times,c) for c in coordinates.T],axis=1).reshape(-1,3,3)
    segments=np.diff(interpolated,axis=1)
    lengths=np.linalg.norm(np.diff(arm,axis=1),axis=2).mean(axis=0)
    target_height=(segments[:,:,1]/np.linalg.norm(segments,axis=2)*lengths).sum(axis=1)
    wrist_height=arm[:,2,1]-arm[:,0,1]
    def first_rise(height):
        if height[0]>0:
            return None  # The initial rise preceded the observed interval.
        indices=np.flatnonzero(height>0)
        return round(float(times[indices[0]]),3) if len(indices) else None
    target=first_rise(target_height)
    actual=first_rise(wrist_height)
    return dict(target_s=target,simulated_s=actual, target_initially_above=bool(target_height[0]>0),
                simulated_initially_above=bool(wrist_height[0]>0),delay_ms=round((actual-target)*1000) if actual is not None and target is not None else None)

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--development',action='store_true',help='Score the shoulder-crossing motions in the five-skill matrix.')
development=parser.parse_args().development
suffix='' if development else '-distinct'
report=root/f'standing-set/chest-relative-d675-velocity0.125-preview60ms{suffix}-step-support.json'
results=[]
for pair in json.loads(report.read_text()):
    a,b=pair['baseline'],pair['candidate']
    if b['skill'] not in ('right-wave','raise-left','raise-right'):
        continue
    with np.load(root/a['trial']/'motion.npz') as before, np.load(root/b['trial']/'motion.npz') as after:
        np.testing.assert_array_equal(before['time_s'],after['time_s'])
    baseline,candidate=crossings(a),crossings(b)
    assert baseline['target_s']==candidate['target_s']
    side=int(b['skill']!='raise-left')
    results.append(dict(skill=b['skill'],source=Path(b['trial']).parent.name,build=b['build'],
                        baseline=baseline,preview=candidate,
                        wrist_error_before=a['mean_wrist_error_arm_lengths'][side],
                        wrist_error_after=b['mean_wrist_error_arm_lengths'][side],
                        baseline_passed=pair['baseline_step_audit']['step_passed'],
                        preview_passed=pair['step_audit']['step_passed']))
output='preview60ms-development-shoulder-timing.json' if development else 'preview60ms-shoulder-timing.json'
report.with_name(output).write_text(json.dumps(results,indent=2)+'\n')
