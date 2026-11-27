"""Freeze inference for all rigs and then score against their own realized world trajectories."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import numpy as np
here=Path(__file__).resolve().parent
bank=here.parent

def read(path):
    return json.loads(path.read_text())

# Compare the reserved nominal build under its original frozen inference as well.
dirs=[(bank,'clearance-2611252107'),*((here,p.name) for p in sorted(here.glob('body-*-arm-*')))]
parser=argparse.ArgumentParser()
parser.add_argument('--reserved-raises', action='store_true')
reserved=parser.parse_args().reserved_raises
if reserved:
    here=bank/'reserved-raises'
    dirs=[(here,name) for name in sorted({row['clip'] for row in read(here/'images.json').values()})]
    assert dirs
weights=np.load(bank/'vitpose-fusion.npz')['weights']
assert read(here/'vitpose-native.json')['model_hashes']==read(bank/'vitpose-native.json')['model_hashes']
predictions={}
for base,name in dirs:
    filemap=read(base/'images.json')
    poses=read(base/'vitpose-predictions.json')['rows']
    frames={(m['tick'],m['view']):poses[k] for k,m in filemap.items() if m['clip']==name}
    rows=[]
    for tick in range(12):
        for side in ('left','right'):
            x=[1.]
            for view in ('front','orbit'):
                names=[side+'_'+j for j in ('shoulder','elbow','wrist')]
                people=frames[tick,view]
                if len(people)!=1 or not all(j in people[0] for j in names):continue
                arm=np.array([people[0][j] for j in names])
                lengths=np.linalg.norm(np.diff(arm,axis=0),axis=1)
                if min(lengths)>=2:
                    x.extend((arm[0,1]-arm[1:,1])/sum(lengths))
            rows.append(dict(tick=tick,side=side,estimate=float(x@weights) if len(x)==5 else None))
    predictions[name]=rows
(here/'frozen.json').write_text(json.dumps(predictions))
reference=read(bank/'clearance-2611252107/capture/scene.json')['shots']
report={}
for base,name in dirs:
    folder=base/name
    shots=read(folder/'capture/scene.json')['shots']
    if reserved:
        for shot in shots:
            original=next(s for s in reference if s['view']==shot['view'])
            assert not np.allclose(shot['world_to_camera_cv'],original['world_to_camera_cv'])
    else:
        assert shots==reference
    sim,=folder.glob('standing-controller-*/motion.npz')
    with np.load(sim) as f:
        yup=f['positions_y_up']
        loads=f['ground_normal_N_left_right_other']
    arms=yup[:,[16,18,20,17,19,21]].reshape(-1,2,3,3)
    height=arms[:,:,2,1]-arms[:,:,0,1]
    norm=height/np.linalg.norm(np.diff(arms,axis=2),axis=3).sum(axis=2)
    counts=Counter(); errors=[]
    for r in predictions[name]:
        tick=shots[r['tick']]['source_tick']
        assert shots[r['tick']]['view']=='front'
        actual=float(norm[tick,int(r['side']=='right')])
        estimate=r['estimate']
        if estimate is not None:errors.append(abs(estimate-actual))
        if actual>0:counts['actual_above']+=1
        if estimate is None or abs(estimate)<.1:counts['withheld']+=1
        else:
            counts[('correct' if (estimate>0)==(actual>0) else 'wrong')+('_above' if estimate>0 else '_below')]+=1
        r['world_height_arm_lengths']=actual
    report[name]=dict(counts=counts,mean_absolute_error_arm_lengths=float(np.mean(errors)) if errors else None,
        measured_errors=len(errors),full_rate_peak_right_m=float(height[:,1].max()),
        full_rate_peak_right_arm_lengths=float(norm[:,1].max()),minimum_root_m=read(sim.with_name('report.json'))['root_height_min_m'],
        feet_loaded_ticks=int((loads[:,:2].sum(axis=1)>0).sum()),ticks=len(yup),rows=predictions[name])
    print(name,counts,report[name]['mean_absolute_error_arm_lengths'],report[name]['feet_loaded_ticks'])
(here/'scores.json').write_text(json.dumps(dict(weights_sha256=hashlib.sha256((bank/'vitpose-fusion.npz').read_bytes()).hexdigest(),rigs=report),indent=2))
