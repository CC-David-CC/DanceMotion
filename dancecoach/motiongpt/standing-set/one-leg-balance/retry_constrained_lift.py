"""Retry the short left-stance hold with a longer dwell at its generated ankle peak."""
import json
import subprocess
import sys
import numpy as np
from score import here, digest, replay

root=here/'prompted-transfer-control'
original=root/'left-constrained'
out=root/'left-dwell-retry'
out.mkdir(exist_ok=True)
with np.load(original/'motion.npz') as data:
    pose=data['positions_y_up']
peak=int(np.argmax(pose[:,8,1]))
extra=16 # 0.8 s at the 20 Hz reference rate
sequence=np.concatenate((pose[:peak+1],np.repeat(pose[peak:peak+1],extra,axis=0),pose[peak+1:]))
np.testing.assert_array_equal(np.delete(sequence,np.s_[peak+1:peak+1+extra],axis=0),pose)
np.savez_compressed(out/'motion.npz',positions_y_up=sequence)
flags=['--standing-controller','--standing-target',str(out/'motion.npz'),'--capture-hz','50',
       '--arm-gravity','--track-weight-shift','--lateral-damping','450','--load-gated-lift','left',
       '--center-over-shoe','--hip-transfer','--anticipate-landing','--bilateral-landing','--landing-transfer',
       '--swing-pitch','--stance-pressure','--level-shoes','--brake-transfer','--trial-rig',str(here/'flat-roll-ankles.xml')]
with (out/'controller.log').open('w') as log:
    subprocess.run([sys.executable,str(here.parents[1]/'track_arms.py'),*flags],stdout=log,stderr=log,check=True)
trial,=out.glob('standing-*-flat-roll-ankles')
first,=original.glob('standing-*-flat-roll-ankles')
report=json.loads((trial/'report.json').read_text())
prior=json.loads((first/'report.json').read_text())
assert report['rig_sha256']==prior['rig_sha256'] and report['target_sha256']==digest(out/'motion.npz')
results=dict(request='Hold the right foot clear for at least two seconds on the left stance foot, then recover.',
             reference_added_s=extra/20,source_peak_frame_zero_based=peak,rig_sha256=report['rig_sha256'],
             original=replay(first),retry=replay(trial))
(out/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
