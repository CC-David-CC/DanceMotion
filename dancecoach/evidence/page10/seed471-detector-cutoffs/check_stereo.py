"""Check whether synchronized wrist pairs support consistent labels across the two views."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root/'observer/single_view'))
from triangulate import reconstruct

def read(path):
    return json.loads(path.read_text())

rig=root/'motiongpt/standing-set/candidates/raise-right-261125471/standing-controller-50hz-d450-world-arms2x/blender-views/calibration-and-joints.json'
cameras={name:{k:v[k] for k in ('projection','world_to_camera','resolution')}
         for name,v in read(rig)['views'].items()}
path=here/'low/predictions.json'
poses={(r['tick'],r['view']):r['poses'] for r in read(path)['rows']}

def residual(uv):
    xyz=reconstruct(uv,cameras)
    errors=[]
    for name,camera in cameras.items():
        clip=np.array(camera['projection'])@camera['world_to_camera']@np.r_[xyz,1]
        if clip[3]<=0:return None
        px=(1+clip[:2]/clip[3]*[1,-1])*np.array(camera['resolution'])/2
        errors.append(np.linalg.norm(px-uv[name]))
    return float(max(errors))

decisions=[]
for tick in sorted({tick for tick,_ in poses}):
    errors={}
    for name,other_joint in [('right',10),('left',9)]:
        coords={}
        for view,joint in [('front',10),('oblique',other_joint)]:
            options=poses[tick,view]
            if len(options)==1 and options[0]['scores'][joint]>=.2:
                coords[view]=np.asarray(options[0]['points'][joint])
        errors[name]=residual(coords) if len(coords)==2 else None
    passing=[name for name,value in errors.items() if value is not None and value<=3]
    outcome='insufficient'
    if all(v is not None for v in errors.values()):
        outcome=passing[0] if len(passing)==1 else ('ambiguous' if passing else 'neither')
    decisions.append(dict(frame=tick,errors_px=errors,consistent_oblique_label=outcome))
frozen=here/'stereo-wrist-decisions.json'
frozen.write_text(json.dumps(dict(predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    criterion='Both labels testable, unique match with maximum two-view reprojection error <=3 px',rows=decisions),indent=2)+'\n')

reference={r['frame']:r for r in read(here/'evaluation.json')['rows'] if r['view']=='front' and r['cutoff']==.7}
counts={}
for d in read(frozen)['rows']:
    r=reference[d['frame']]
    status=('no accepted arm' if r['estimate'] is None else 'closer to left' if
            r['opposite_wrist_distance_px']<r['wrist_error_px'] else 'closer to right')
    counts.setdefault(status,Counter())[d['consistent_oblique_label']]+=1
misses=[d for d in decisions if reference[d['frame']]['reference']>0 and
        reference[d['frame']]['estimate'] is not None and reference[d['frame']]['estimate']<=0]
report=dict(counts=counts,front_missed_raises=misses)
(here/'stereo-wrist-evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)

# Test the stronger claim: both wrists must have a unique one-to-one assignment.
permutations=[]
for tick in sorted(reference):
    wrists={}
    for view in cameras:
        options=poses[tick,view]
        if len(options)==1 and min(options[0]['scores'][9:11])>=.2:
            wrists[view]=np.array(options[0]['points'][9:11])
    fits=[]
    if len(wrists)==2:
        for swap in (False,True):
            correspondences=[dict(front=wrists['front'][i^swap],oblique=wrists['oblique'][i]) for i in range(2)]
            costs=[residual(uv) for uv in correspondences]
            if all(c is not None and c<=3 for c in costs):
                fits.append(dict(swap_front=swap,right_xyz=reconstruct(correspondences[1],cameras).tolist()))
    permutations.append(dict(frame=tick,unique=fits[0] if len(fits)==1 else None))
pair_file=here/'stereo-bilateral-decisions.json'
pair_file.write_text(json.dumps(permutations,indent=2)+'\n')
scored=[]
with np.load(rig.parents[1]/'motion.npz') as motion:
    truth=motion['positions_y_up'][::10,21][:,[0,2,1]]*[1,-1,1]
for pair in read(pair_file):
    if pair['unique'] is None:continue
    fit=pair['unique']
    scored.append(dict(frame=pair['frame'],swap_front=fit['swap_front'],
                       right_error_cm=float(100*np.linalg.norm(np.asarray(fit['right_xyz'])-truth[pair['frame']]))))
report['bilateral_oblique_anchored']=scored
(here/'stereo-wrist-evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
print('Bilateral',len(scored),'accepted,',sum(r['swap_front'] for r in scored),'swapped.',
      'Missed raises:',[r for r in scored if r['frame'] in {m['frame'] for m in misses}])
