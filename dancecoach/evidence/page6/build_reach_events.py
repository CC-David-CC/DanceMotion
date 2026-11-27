"""Index measured coverage and transitions in the refined two-size replay for lab chat."""
import argparse
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--wave',action='store_true')
wave=parser.parse_args().wave
suffix='-sized-wave' if wave else ''
report=json.loads((root/'evidence/page9/stereo-wrist'/f'rgb-reach-length-checked{suffix}.json').read_text())
source='candidates/right-wave-261125451' if wave else 'raise-right'
video='two-size-wave-tracking.mp4' if wave else 'two-size-reach-refined.mp4'
prefix='wave-reach-' if wave else 'size-reach-'
site = root/'site/6'
path = site/'events.json'
record = json.loads(path.read_text())
session = 'refined-arm-extension'
if wave:
    session='wave-tracking'
events = []


def add(key, label, start, end, **fields):
    events.append(dict(id=prefix+key, session=session, label=label, video=video,
                       start_s=start, end_s=end, **fields))


builds = {}
for rig, result in report['trials'].items():
    directory=root/'motiongpt/standing-set'/source/rig
    scale=json.loads((directory/'report.json').read_text())['body_scale']
    with np.load(directory/'blender-views/size-test/arm-length-checked-predictions.npz') as predictions:
        segment_ratios=predictions['estimated_lengths_m']/predictions['initial_segment_lengths_m']
        np.testing.assert_array_equal(predictions['frame_indices'],[s['frame_index'] for s in result['samples']])
        builds['smaller' if scale<1 else 'larger']=(result,segment_ratios)
lengths={row['frames'] for row,_ in builds.values()}
assert len(lengths)==1 and set(builds)=={'smaller','larger'}
frames=lengths.pop()
counts=', '.join(f"{name} {row['measured']}/{frames}" for name,(row,_) in builds.items())
add('coverage',('Nine-second wave tracking coverage on both dancers' if wave else 'Refined two-size arm extension replay coverage for the seven-second right arm raise')+' · '+counts,0,frames/5,
    method='Reach is 3D shoulder-to-wrist distance divided by upper arm plus forearm length. Each RGB estimate uses two fixed camera views of a synthetic dancer.',
    results={name:dict(measured=row['measured'],total=row['frames'],
                       mean_absolute_error_percentage_points=round(row['mean_abs_error_pp'],2))
             for name,(row,_) in builds.items()})
add('initialization','First second used to estimate arm segment lengths',0,1,
    method='The model uses the first five samples to establish separate median upper-arm and forearm lengths for each build. Reach is unavailable during initialization.')
previous=None
for i in range(5,frames):
    available=tuple(row['samples'][i]['estimate_percent'] is not None for row,_ in builds.values())
    if previous==available:
        events[-1]['end_s']=round((i+1)/5,1)
        continue
    previous=available
    observation={}
    for name,(row,ratios) in builds.items():
        sample=row['samples'][i]
        observation[name]=dict(simulator_reach_percent=round(sample['truth_percent'],1),
                               estimated_reach_percent=None if sample['estimate_percent'] is None else round(sample['estimate_percent'],1),
                               estimated_upper_arm_percent_of_initial=round(100*ratios[i,0],1),
                               estimated_forearm_percent_of_initial=round(100*ratios[i,1],1))
    label=', '.join(name+' '+('measured' if value else 'withheld') for name,value in zip(builds,available))
    add(str(i),f'{i/5:g} s · {label}',i/5,(i+1)/5,first_sample=observation,
        interpretation='Values are for the first sample of this interval. An estimated segment outside 80–120% of its initial median fails the length check. Simulator truth is available independently.')
record['events']=[e for e in record['events'] if not e['id'].startswith(prefix)]+events
path.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
