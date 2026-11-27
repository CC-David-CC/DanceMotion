"""Causal stereo torso tracklets. Inputs are detections, camera matrices and sample times."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from pair_views import TORSO,associate,intersect

def torso_center(left,right,cameras,rule):
    joints={}
    for joint in TORSO:
        if joint in left and joint in right:
            point=intersect(cameras,[left[joint],right[joint]])
            if point is not None:joints[joint]=point
    shoulders=[p for j,p in joints.items() if j.endswith('shoulder')]
    hips=[p for j,p in joints.items() if j.endswith('hip')]
    if len(joints)<3 or not shoulders or not hips:return None
    shoulder=np.mean(shoulders,axis=0)
    hip=np.mean(hips,axis=0)
    length=np.linalg.norm(shoulder-hip)
    lo,hi=rule['torso_length_m']
    if not lo<=length<=hi or (shoulder-hip)[2]<rule['min_vertical_component']*length:return None
    return (shoulder+hip)/2

def track_pair(frames,views,rule):
    tracks={}
    next_id=1
    rows=[]
    for step,(tick,shots) in enumerate(sorted(frames.items())):
        a,b=[shots[v] for v in views]
        cameras=[np.array(s['K'])@np.array(s['extrinsic'])[:3] for s in (a,b)]
        time=a['time_s']
        assert time==b['time_s']
        candidates=[]
        for i,j in associate(a['poses'],b['poses'],cameras):
            center=torso_center(a['poses'][i],b['poses'][j],cameras,rule)
            row=dict(tick=tick,views=views,detections=[i,j],track=None,observations=0)
            rows.append(row)
            if center is not None:candidates.append((row,center))
        live=[k for k,t in tracks.items() if step-t[0]<=rule['max_gap_samples']]
        cost=np.full((len(live),len(candidates)),1e6)
        for i,k in enumerate(live):
            _,last_t,last_pos,_=tracks[k]
            bound=rule['position_slack_m']+rule['max_speed_m_s']*(time-last_t)
            for j,(_,pos) in enumerate(candidates):
                distance=np.linalg.norm(pos-last_pos)
                if distance<=bound:cost[i,j]=distance
        ti,di=linear_sum_assignment(cost)
        assigned={d:live[t] for t,d in zip(ti,di) if cost[t,d]<1e6}
        for j,(row,pos) in enumerate(candidates):
            if j in assigned:
                k=assigned[j]
                count=tracks[k][3]+1
            else:
                k=next_id
                next_id+=1
                count=1
            tracks[k]=(step,time,pos,count)
            row.update(track=k,observations=count,center_m=pos.tolist())
    return rows

if __name__=='__main__':
    shots=json.loads(Path(sys.argv[1]).read_text())
    rule=json.loads(Path(sys.argv[2]).read_text())
    frames={}
    for s in shots:frames.setdefault(s['tick'],{})[s['view']]=s
    rows=[r for pair in combinations(sorted(next(iter(frames.values()))),2) for r in track_pair(frames,pair,rule)]
    print(json.dumps(rows,allow_nan=False))
