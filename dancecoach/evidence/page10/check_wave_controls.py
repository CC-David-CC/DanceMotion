"""Run the frozen tracker as a separate process and compare non-wave trials with truth."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root/'motiongpt'))
from run_standing_suite import wave_crossings

candidates=root/'motiongpt/standing-set/candidates'
cal=candidates/'right-wave-261125420/standing-controller-50hz-d450/blender-views/calibration-and-joints.json'
trials={'stand':'stand-261125410/standing-controller-50hz',
        'bend':'stand-261125410/standing-controller-50hz-d450-arm-gravity-body1.0-arm1.0-thigh1.0-shin1.0-torso1.1-scaled-gains-bend',
        'raise':'raise-right-261125471/standing-controller-50hz-d450-world-arms2x',
        'wave':'right-wave-261125420/standing-controller-50hz-d450'}
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--include-raise',action='store_true')
augmented=parser.parse_args().include_raise
prefix='wave-kernel-with-raise' if augmented else 'wave-kernel-four'
suffix='-with-raise' if augmented else ''
report={}
for name,trial in trials.items():
    video=root/'site/10/wave-420-two-views-50hz.mp4' if name=='wave' else here/f'control-{name}-50hz.mp4'
    output=here/f'control-{name}{suffix}-predictions.npz'
    subprocess.run([sys.executable,str(here/'infer_wave_tracker.py'),str(video),str(cal),str(output),'--weights',str(here/(prefix+'-weights.npz'))],check=True)
    with np.load(output) as saved:
        pred=saved['xyz']
    if name=='wave':
        with np.load(here/(prefix+'-predictions.npz')) as prior:
            np.testing.assert_allclose(prior['420'],pred,atol=1e-5)
    with np.load(candidates/trial/'motion.npz') as data:
        truth=data['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]].copy()
    truth[:,:,1]*=-1
    assert truth.shape==pred.shape
    row=dict(video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),trial=trial,frames=len(pred),
             mean_wrist_cm=float(100*np.linalg.norm(pred[:,2]-truth[:,2],axis=1).mean()))
    for source,xyz in [('reference',truth),('prediction',pred)]:
        arm=xyz[:,2]-xyz[:,0]
        intervals=wave_crossings(arm[:,0],arm[:,2]>0)
        row[source]=dict(above_shoulder_frames=int((arm[:,2]>0).sum()),
                         excursion_frames=[frames for _,frames in intervals],
                         complete_waves=sum(len(frames)//2 for _,frames in intervals))
    report[name]=row
(here/('wave-negative-controls'+suffix+'.json')).write_text(json.dumps(report,indent=2)+'\n')
