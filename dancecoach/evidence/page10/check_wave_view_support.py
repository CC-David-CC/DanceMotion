"""Trace wrist-height and lateral-motion evidence for stereo wave candidates."""
import json
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path[:0]=[str(root/'motiongpt'),str(root/'observer/single_view')]
from run_standing_suite import wave_crossings
from triangulate import reconstruct
from infer_wave_tracker import supported_excursions

def project(xyz,c):
    matrix=np.asarray(c['projection'])@c['world_to_camera']
    clip=xyz@matrix[:,:3].T+matrix[:,3]
    return (1+clip[:,:,:2]/clip[:,:,3:]*[1,-1])*np.asarray(c['resolution'])/2

def count(xyz,gate=None):
    arm=xyz[:,2]-xyz[:,0]
    raised=arm[:,2]>0
    if gate is not None:
        raised &= gate
    segments=wave_crossings(arm[:,0],raised)
    excursions=[frames for _,frames in segments if frames]
    return dict(excursions=excursions,complete_waves=sum(len(v)//2 for v in excursions))

controls=json.loads((here/'wave-negative-controls-with-raise.json').read_text())
cases={k:v['trial'] for k,v in controls.items()}
cases['long_wave']='right-wave-261125451/standing-controller-50hz-d450'
base=root/'motiongpt/standing-set/candidates'
report={}
for name,trial in cases.items():
    # All controls were rendered with the seed 420 cameras.
    camera_trial=cases['wave'] if name!='long_wave' else trial
    cams=json.loads((base/camera_trial/'blender-views/calibration-and-joints.json').read_text())['views']
    if name=='long_wave':
        with np.load(here/'wave-kernel-with-raise-predictions.npz') as saved:
            pixels={v:saved[f'451_{v}_pixels'] for v in cams}
    else:
        with np.load(here/f'control-{name}-with-raise-predictions.npz') as saved:
            pixels={v:saved[v] for v in cams}
    xyz=reconstruct(pixels,cams)
    with np.load(base/trial/'motion.npz') as saved:
        truth=saved['positions_y_up'][:,[17,19,21]][:,:,[0,2,1]].copy()
    truth[:,:,1]*=-1
    image_truth={v:project(truth,c) for v,c in cams.items()}
    above={v:p[:,0,1]>p[:,2,1] for v,p in pixels.items()}
    row={'truth':count(truth),'recovered':count(xyz),'both_show_wrist_raised':count(xyz,above['front'] & above['oblique']),
         'reference_substitution':{},'crossing_frames':[]}
    assert row['both_show_wrist_raised']['excursions']==[fs for _,fs in supported_excursions(xyz,pixels) if fs]
    for v in cams:
        replaced={**pixels,v:image_truth[v]}
        row['reference_substitution'][v]=count(reconstruct(replaced,cams))
    for bout in row['recovered']['excursions']:
        for t in bout:
            values={}
            for v in cams:
                p=pixels[v][t]
                q=image_truth[v][t]
                values[v]=dict(estimated_wrist_above_shoulder_px=float(p[0,1]-p[2,1]),
                               true_wrist_above_shoulder_px=float(q[0,1]-q[2,1]),
                               shoulder_error_px=float(np.linalg.norm(p[0]-q[0])),
                               wrist_error_px=float(np.linalg.norm(p[2]-q[2])))
            row['crossing_frames'].append(dict(frame=t,time_s=t/50,views=values))
    report[name]=row
(here/'wave-view-support.json').write_text(json.dumps(report,indent=2)+'\n')
