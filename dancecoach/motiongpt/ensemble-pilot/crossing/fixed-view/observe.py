"""Retain identities using recent fixed-view evidence, then test new stereo observations."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from pair_views import TORSO

def torso(pose):
    points={k:np.asarray(pose[k]) for k in TORSO if k in pose}
    if len(points)<3:return None
    center=lambda joint:np.mean([p for k,p in points.items() if k.endswith(joint)],axis=0)
    scale=np.linalg.norm(center('shoulder')-center('hip'))
    return (points,max(1.,scale))

def run(shots,decisions,rule):
    records=[]
    tracks={}
    for shot in sorted((s for s in shots if s['view']=='front'),key=lambda s:s['tick']):
        tick,now=shot['tick'],shot['time_s']
        stereo={r['detections'][0]:r for r in decisions if r['tick']==tick and r['observations']>=2}
        poses=[torso(p) for p in shot['poses']]
        active=[k for k,t in tracks.items() if now-t['time']<=rule['max_gap_s']+1e-8]
        cost=np.full((len(active),len(poses)),1e6)
        for i,k in enumerate(active):
            t=tracks[k]
            previous,scale=t['torso']
            for j,desc in enumerate(poses):
                if desc is None:continue
                points,new_scale=desc
                common=points.keys() & previous.keys()
                if len(common)<3:continue
                d=np.mean([np.linalg.norm(points[n]-previous[n]) for n in common])/((scale+new_scale)/2)
                if d<=rule['position_slack_torsos']+rule['max_motion_torsos_per_s']*(now-t['time']):
                    cost[i,j]=d
        linked={}
        ri,cj=linear_sum_assignment(cost)
        for i,j in zip(ri,cj):
            if cost[i,j]>=1e6:continue
            others=np.r_[np.delete(cost[i],j),np.delete(cost[:,j],i)]
            if len(others) and others.min()-cost[i,j]<rule['ambiguity_margin_torsos']:continue
            linked[int(j)]=active[i]
        for j,desc in enumerate(poses):
            obs=stereo.get(j)
            track=linked.get(j)
            if track is None:
                if obs is None or desc is None:continue
                track=len(tracks)+1
            state='fixed'
            if obs is not None:
                prior=tracks.get(track)
                if prior is None or np.linalg.norm(np.subtract(prior['xyz'],obs['center_m']))<=rule['stereo_center_slack_m']+rule['stereo_speed_m_s']*(now-prior['stereo_time']):
                    state='stereo'
            if state=='stereo':
                xyz,stereo_time=obs['center_m'],now
            else:
                xyz,stereo_time=tracks[track]['xyz'],tracks[track]['stereo_time']
            tracks[track]=dict(time=now,torso=desc,xyz=xyz,stereo_time=stereo_time)
            records.append(dict(tick=tick,track=track,state=state,front=j,
                                orbit=obs['detections'][1] if state=='stereo' else None,
                                center_m=xyz if state=='stereo' else None))
    return records

if __name__=='__main__':
    print(json.dumps(run(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),allow_nan=False))
