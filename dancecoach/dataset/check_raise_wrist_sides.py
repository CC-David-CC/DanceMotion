"""Compare stereo pairings of both wrists; then score side identity against the simulation."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'observer/single_view'))
from triangulate import reconstruct

folder = here/'raise-471-projections'
out = folder/'vitpose'
path = out/'predictions.json'
predictions = json.loads(path.read_text())
camera_ids = {'front':'cam-0488','oblique':'cam-0662'}
cases = {}
for case in ('rgb','skin','rgb-wide','skin-wide'):
    cameras, matrices = {}, {}
    for view, camera in camera_ids.items():
        capture = json.loads((folder/(case+'-samples')/camera/'capture.json').read_text())
        w,h = capture['design']['resolution_px']
        cameras[view] = dict(resolution=[480,round(480*h/w)],projection=capture['projection'],
                             world_to_camera=capture['samples'][0]['world_to_camera'])
        matrices[view] = np.array(cameras[view]['projection']) @ cameras[view]['world_to_camera']
    poses = {(r['view'],r['tick']):r['poses'][0] for r in predictions['rows'] if r['case']==case}
    rows=[]
    for tick in sorted({t for _,t in poses}):
        observations = {v:poses[name,tick] for v,name in camera_ids.items()}
        candidates=[]
        for swap in (False, True):
            uv={v:np.array(obs['points'])[[10,9] if swap and v=='oblique' else [9,10]] for v,obs in observations.items()}
            xyz=reconstruct(uv,cameras)
            residual=[]
            for v in cameras:
                clip=np.c_[xyz,np.ones(2)] @ matrices[v].T
                xy=(1+clip[:,:2]/clip[:,3:]*[1,-1])*np.array(cameras[v]['resolution'])/2
                residual.extend(np.linalg.norm(xy-uv[v],axis=1) if np.all(clip[:,3]>0) else [1e6,1e6])
            candidates.append(dict(max_error_px=max(residual),right_xyz_m=xyz[1].tolist()))
        score=min(min(obs['scores'][9:11]) for obs in observations.values())
        accepted=[i for i,c in enumerate(candidates) if score>=.2 and c['max_error_px']<=3]
        rows.append(dict(frame=tick,min_score=score,candidates=candidates,
                         pairing=accepted[0] if len(accepted)==1 else None))
    cases[case]=rows
frozen=out/'bilateral-pairings.json'
frozen.write_text(json.dumps(dict(anchor='Camera 488 anatomical labels',candidate_order=['same labels','swap camera 662 wrists'],
                                 predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),cases=cases),indent=2)+'\n')

source=json.loads((folder/'report.json').read_text())
motion=here.parent/source['source']
assert hashlib.sha256(motion.read_bytes()).hexdigest()==source['source_sha256']
with np.load(motion) as data:
    truth=data['positions_y_up'][:,[20,21]][:,:,[0,2,1]]*[1,-1,1]
scores={}
for case,rows in cases.items():
    view_scores={}
    for camera in camera_ids.values():
        capture=json.loads((folder/(case+'-samples')/camera/'capture.json').read_text())
        matrix=np.array(capture['projection'])@capture['samples'][0]['world_to_camera']
        w,h=capture['design']['resolution_px']
        samples=[]
        for r in predictions['rows']:
            if r['case']!=case or r['view']!=camera:continue
            pose=r['poses'][0]
            if pose['scores'][10]<.2:continue
            clip=np.c_[truth[r['tick']],np.ones(2)]@matrix.T
            true_uv=(1+clip[:,:2]/clip[:,3:]*[1,-1])*[240,round(480*h/w)/2]
            errors=np.linalg.norm(true_uv-pose['points'][10],axis=1)
            samples.append(dict(frame=r['tick'],left_distance_px=errors[0],right_distance_px=errors[1]))
        closer=[s for s in samples if s['left_distance_px']<s['right_distance_px']]
        view_scores[camera]=dict(scored=len(samples),closer_to_left=len(closer),
                                 closer_to_left_and_within_10px=sum(bool(s['left_distance_px']<=10) for s in closer),samples=samples)
    kept=[]
    for row in rows:
        if row['pairing'] is None:continue
        xyz=row['candidates'][row['pairing']]['right_xyz_m']
        errors=np.linalg.norm(truth[row['frame']]-xyz,axis=1)*100
        kept.append(dict(frame=row['frame'],swapped=bool(row['pairing']),left_error_cm=errors[0],right_error_cm=errors[1]))
    scores[case]=dict(views=view_scores,accepted=kept)
(out/'wrist-side-scores.json').write_text(json.dumps(dict(frozen_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest(),cases=scores),indent=2)+'\n')
for case,result in scores.items():
    print(case,[(s['scored'],s['closer_to_left'],s['closer_to_left_and_within_10px']) for s in result['views'].values()],result['accepted'])
