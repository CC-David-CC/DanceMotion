"""Assess fixed-only claims against current camera observations and the last stereo anchor."""
import json,sys
from pathlib import Path
import numpy as np
from pair_views import intersect,TORSO

def torso(pose):
    positions={j:np.array(pose[j]) for j in TORSO if j in pose}
    if len(positions)<3:return None
    upper,lower=[np.mean([p for j,p in positions.items() if j.endswith(part)],axis=0) for part in ['shoulder','hip']]
    return (upper+lower)/2,max(1.,np.linalg.norm(upper-lower))

def project(camera,world):
    pixel=camera@np.r_[world,1.]
    return pixel[:2]/pixel[2] if pixel[2]>0 else None

def run(shots,records,rule):
    views={(s['tick'],s['view']):s for s in shots}
    anchors={}
    decisions=[]
    for row in sorted(records,key=lambda r:r['tick']):
        k,tick=row['track'],row['tick']
        fixed,orbit=[views[tick,v] for v in ('front','orbit')]
        now=fixed['time_s']
        if row['state']=='stereo':
            anchors[k]=now,row['center_m']
            continue
        stamp,world=anchors[k]
        age=now-stamp
        cameras=[np.array(s['K'])@np.array(s['extrinsic'])[:3] for s in [fixed,orbit]]
        center,scale=torso(fixed['poses'][row['front']])
        separated=all(np.linalg.norm(c-center)>rule['max_other_fixed_distance_torsos']*(sz+scale)/2
                      for i,pose in enumerate(fixed['poses']) if i!=row['front'] and (desc:=torso(pose)) is not None for c,sz in [desc])
        expected=project(cameras[1],world)
        candidates=[]
        for i,pose in enumerate(orbit['poses']):
            desc=torso(pose)
            if expected is None or desc is None:continue
            p,sz=desc
            distance=float(np.linalg.norm(expected-p)/sz)
            position=intersect(cameras,[center,p])
            if position is None:continue
            error=max(np.linalg.norm(project(cam,position)-point) for cam,point in zip(cameras,[center,p]))
            if error<=rule['max_reprojection_px']:candidates.append((distance,i))
        candidates.sort()
        unique=bool(candidates and candidates[0][0]<=rule['max_anchor_center_distance_torsos'] and
                    (len(candidates)==1 or candidates[1][0]-candidates[0][0]>=rule['min_separation_margin_torsos']))
        recent=age<=rule['max_anchor_age_s']+1e-8
        checks=[True,recent,recent and separated,recent and unique,recent and unique and separated]
        decisions.append(dict(tick=tick,track=k,front=row['front'],moving_candidate=candidates[0][1] if unique else None,
                              age_s=age,separated=separated,unique=unique,accepted=[s for s,on in zip(rule['conditions'],checks) if on]))
    return decisions

if __name__=='__main__':
    print(json.dumps(run(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),allow_nan=False))
