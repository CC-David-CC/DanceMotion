"""Use the simulator only in evaluation to trace the longer-torso extra wave."""
import json
from itertools import combinations
import numpy as np
from count_observed_waves import here, count

site=here.parents[2]/'site/6'
trial,=(here/'composed-held-first').glob('*body1.1*')
with np.load(trial/'motion.npz') as a:
    reference=a['positions_y_up'][:,[16,17,19,21],:][:,:,[0,2,1]].copy()
    reference[:,:,1]*=-1
with np.load(here/'arm-heatmap-transfer/held-torso/background-weights/original-arm-flow.npz') as a:
    observed=a['xyz']
    ages=a['view_age_frames']
extra=count(observed)['repetitions'][2]
assert len(count(reference)['repetitions'])==2
times=extra['crossing_s']
names=['left shoulder','right shoulder','right elbow','right wrist']
rows=[]
for t in times:
    tick=round(t*50)
    row=dict(time_s=t,reference_wrist_above_elbow_cm=100*(reference[tick,3,2]-reference[tick,2,2]),
             observed_wrist_above_elbow_cm=100*(observed[tick,3,2]-observed[tick,2,2]),joints={})
    for j,name in enumerate(names):
        err=np.linalg.norm(reference[tick,j]-observed[tick,j])
        row['joints'][name]=dict(error_cm=float(100*err) if np.isfinite(err) else None,
                                front_frames_since_detection=int(ages[0,tick,j]),
                                oblique_frames_since_detection=int(ages[1,tick,j]))
    rows.append(row)
directory=here/'arm-heatmap-transfer/held-torso'
zoom=json.loads((directory/'zoom.json').read_text())
cameras=json.loads((here/'composed-half-speed/camera-matrices.json').read_text())
for view,cam in cameras.items():
    calibration=np.array(cam['projection'])@np.array(cam['world_to_camera'])
    projected=np.column_stack((reference[:,3],np.ones(len(reference))))@calibration.T
    true_px=(projected[:,:2]/projected[:,3:4]*[.5,-.5]+.5)*320
    with np.load(directory/'background-weights'/f'pred-wave-{view}.npz') as a:
        center=zoom[view]['center_px']
        points=[center+(a[key][:,5]-center)/zoom[view]['scale'] for key in ('original','original_mirror')]
    for row in rows:
        t=round(row['time_s']*50)
        row.setdefault('wrist_pixels',{})[view]=dict(
            model_separation_px=float(np.linalg.norm(points[0][t]-points[1][t])),
            mean_detection_error_px=float(np.linalg.norm((points[0][t]+points[1][t])/2-true_px[t])))
tests=[]
for size in (1,2):
    for indices in combinations(range(4),size):
        xyz=observed.copy()
        for j in indices:
            xyz[:,j]=np.where(np.isfinite(xyz[:,j]),reference[:,j],np.nan)
        r=count(xyz)
        tests.append(dict(substituted=[names[j] for j in indices],crossings_s=r['crossings'],
                          complete_pairs=[p['crossing_s'] for p in r['repetitions']]))
report=dict(interval=extra,frames=rows,substitutions=tests,method='Replace named estimated joints with simulator positions at the same available samples, then rerun the full counter. This diagnostic uses withheld reference truth.')
(site/'actuated-extra-wave-audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(report))
