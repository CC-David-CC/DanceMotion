"""Freeze filtered and unfiltered RGB timing decisions, then evaluate the two builds."""
import json
from pathlib import Path
import numpy as np
from count_observed_waves import count,here
from wave_timing_rules import decision,trailing_median

site=here.parents[2]/'site/6'
def timing(track):
    observation=count(track)
    return dict(crossings_s=observation['crossings'],paired_crossings_s=[r['crossing_s'] for r in observation['repetitions']])

cases={}
for rig in ('thighs','torso'):
    directory=here/'arm-heatmap-transfer'/('held-'+rig)
    branches={}
    for pair in ('original','varied'):
        with np.load(directory/'background-weights'/f'{pair}-arm-flow.npz') as a:
            track=a['xyz']
        raw=timing(track)
        filtered=timing(trailing_median(track))
        branches[pair]=dict(raw=raw,filtered=filtered,decision=decision(raw,filtered))
    orders=[branch['decision'].get('longer') for branch in branches.values()]
    cases['longer '+rig]=dict(branches=branches,camera_longer=orders[0] if orders[0]==orders[1] else None,
                              zoom=json.loads((directory/'zoom.json').read_text()))
frozen=here/'composed-held-first/camera-decisions.json'
frozen.write_text(json.dumps(cases,indent=2)+'\n')
cases=json.loads(frozen.read_text())
for row in json.loads((site/'actuated-first-hold.json').read_text())['trials']:
    case=cases[row['build']]
    case['reference']=row['held']
    for branch in case['branches'].values():
        pairs=branch['raw']['paired_crossings_s']
        reference=row['held']['crossings_s']
        if len(pairs)==2:
            branch['paired_crossing_errors_ms']=np.rint(1000*(np.array(pairs).ravel()-reference)).astype(int).tolist()
    print(row['build'],case['camera_longer'],[(k,b['raw']['paired_crossings_s'],b['decision']) for k,b in case['branches'].items()])
(site/'actuated-hold-camera-timing.json').write_text(json.dumps(cases,indent=2)+'\n')
