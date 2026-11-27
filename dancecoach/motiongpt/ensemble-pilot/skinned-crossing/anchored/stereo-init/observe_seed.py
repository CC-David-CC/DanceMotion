"""Initialize anonymous identities from two time-separated stereo observations."""
import json,sys
from pathlib import Path
import numpy as np
from track import track,torso
from pair_views import intersect

floor_check='--floor' in sys.argv
def foot(cam,p):
    if min(p['scores'][15:17])<.2:return None
    px=np.mean(p['points'][15:17],axis=0)
    h=np.linalg.solve(cam[:,[0,1,3]],np.r_[px,1.])
    if h[2]<=1e-8:return None
    return h[:2]/h[2]

def seed(poses,pairs,cams,t):
    accepted=sorted((r['pair'] for r in pairs if r['accepted']),key=lambda p:torso(poses[0][p[0]])[0][0])
    if len(accepted)!=2:return None
    for v in range(2):
        (c,s),(d,h)=[torso(poses[v][p[v]]) for p in accepted]
        if np.linalg.norm(c-d)<(s+h)/2:return None
    if floor_check:
        feet=[[foot(cams[v],poses[v][pair[v]]) for pair in accepted] for v in range(2)]
        if any(p is None for view in feet for p in view):return None
        distances=np.linalg.norm(np.array(feet[0])[:,None,:]-feet[1],axis=2)
        if any(distances[i,i]>.3 or distances[i,i]+.25>min(distances[i,1-i],distances[1-i,i]) for i in (0,1)):
            return None
    positions=[]
    for pair in accepted:
        hips=[]
        for j in (11,12):
            xyz=intersect(cams,[poses[v][pair[v]]['points'][j] for v in range(2)])
            if xyz is None:return None
            hips.append(xyz)
        positions.append(np.mean(hips,axis=0).tolist())
    if np.linalg.norm(np.subtract(*positions))<.4:return None
    return dict(tick=t,pairs=accepted,hips_world_m=positions)

pending={};events={}
def initialize(case,t,poses,pairs,cams):
    proposal=seed(poses,pairs,cams,t)
    if proposal is None:return {}
    prior=pending.get(case)
    if prior is None or t-prior['tick']>25:
        pending[case]=proposal
        return {}
    if t-prior['tick']<10:return {}
    distances=np.linalg.norm(np.array(proposal['hips_world_m'])[:,None,:]-prior['hips_world_m'],axis=2)
    if any(distances[i,i]>.3 or distances[i,i]>=distances[i,1-i] for i in range(2)):return {}
    events[case]=dict(producer='two-observation floor-checked stereo initialization v1' if floor_check else 'two-observation stereo initialization v1',effective_tick=t,
                      evidence=[prior,proposal],reference_view='front',order=['A','B'])
    return {k:p[0] for k,p in zip(('A','B'),proposal['pairs'],strict=True)}

records,cams=[json.loads(Path(p).read_text()) for p in sys.argv[1:3]]
decisions=track(records['rows'],cams,initialize)
if floor_check:
    lookup={(r['case'],r['tick'],r['view']):r['poses'] for r in records['rows']}
    for row,cal in zip(decisions,cams,strict=True):
        for pair in row['stereo']:
            if not pair['accepted']:continue
            feet=[foot(np.array(c),lookup[row['case'],row['tick'],v][i]) for c,v,i in zip(cal['cameras'],('front','orbit'),pair['pair'],strict=True)]
            pair['floor_distance_m']=None if any(f is None for f in feet) else float(np.linalg.norm(feet[0]-feet[1]))
            pair['accepted']=pair['floor_distance_m'] is not None and pair['floor_distance_m']<=.3
print(json.dumps(dict(events=events,rows=decisions)))
