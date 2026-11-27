"""Evaluate frozen counts, timing, and 3D wrist error by measurement origin."""
import json
import numpy as np
from count_observed_waves import here,count

trial, = (here/'composed-half-speed').glob('*body1.1*')
with np.load(trial/'motion.npz') as motion:
    truth = motion['positions_y_up'][:,[16,17,19,21],:][:,:,[0,2,1]].copy()
truth[:,:,1]*=-1
root = here/'arm-heatmap-transfer'
report = dict(method='Forward optical flow per view up to 20 frames (0.4 s) since an agreed heatmap detection. Require forward/backward consistency within 2 px. No tracking across failed flow steps.', reference=count(truth),conditions={})
for name,events in json.loads((root/'flow-wave-counts.json').read_text()).items():
    scene,pair = name.rsplit('-',1)
    with np.load(root/scene/'background-weights'/f'{pair}-arm-flow.npz') as obs:
        age = obs['view_age_frames'][:,:,3]
        error = 100*np.linalg.norm(obs['xyz'][:,3]-truth[:,3],axis=1)
    origins = {}
    for label,selected in [('direct',np.all(age==0,axis=0)),('includes_flow',np.any(age>0,axis=0))]:
        subset = error[selected & np.isfinite(error)]
        origins[label] = dict(frames=len(subset),within_10cm=int(sum(subset<=10)),median_cm=float(np.median(subset)) if len(subset) else None)
    assert sum(r['frames'] for r in origins.values())==np.isfinite(error).sum()
    report['conditions'][name] = dict(observed=events,wrist=origins)
(site:=here.parents[2]/'site/6/planted-wave-optical-flow.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v['wrist'] for k,v in report['conditions'].items()})

session = 'Planted wave on gray — camera-derived repetitions with optical flow'
condition = report['conditions']['mesh-gray-varied']
with np.load(root/'mesh-gray/background-weights/varied-arm-flow.npz') as obs:
    wrist_age = obs['view_age_frames'][:,:,3]
events = []
for i,(observed,reference) in enumerate(zip(condition['observed']['repetitions'],report['reference']['repetitions'],strict=True),1):
    crossings = observed['crossing_s']
    age = wrist_age[:,np.rint(np.array(crossings)*50).astype(int)]
    assert np.all(age>=0)
    events.append(dict(session=session,subject='longer-torso simulated dancer, anatomical right wrist',
                       id=f'planted-gray-flow-wave-{i}',label=f'Camera-counted gray-background wave {i} timing and tracking',
                       repetition=i,video='planted-wave-flow.mp4',start_s=observed['start_s'],end_s=observed['end_s'],
                       camera_crossings_s=crossings,reference_crossings_s=reference['crossing_s'],
                       time_between_camera_crossings_s=round(crossings[1]-crossings[0],2),
                       wrist_source_at_each_crossing=['direct stereo detection' if a==0 else 'includes optical flow' for a in age.max(axis=0)],
                       producer='Frozen varied-background heatmap pair and forward optical flow with supplied stereo calibration at 50 Hz.',
                       uncertainty='The clip start and the two 8 cm lateral crossing times are different timing anchors. The crossing interval measures only the time between the two thresholds.'))
catalog=site.with_name('events.json')
data=json.loads(catalog.read_text())
data['events']=[e for e in data['events'] if e['session']!=session]+events
catalog.write_text(json.dumps(data,indent=2)+'\n')
