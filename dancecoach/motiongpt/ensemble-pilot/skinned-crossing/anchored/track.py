"""Track two independently anchored people through the stationary camera and accepted stereo pairs."""
import json,sys
from pathlib import Path
import numpy as np
from observe import decide

def torso(p):
    pts=np.array([p['points'][i] for i in (5,6,11,12)])
    size=float(np.linalg.norm(pts[:2].mean(0)-pts[2:].mean(0)))
    return np.median(pts,axis=0),max(1.,size)

def nearest(costs):
    choices=sorted(enumerate(costs),key=lambda kv:kv[1])
    if choices and choices[0][1]<=.8 and (len(choices)==1 or choices[1][1]-choices[0][1]>=.25):
        return choices[0][0]
    return None

def track(records,cameras,initialize=None):
    people={(r['case'],r['tick'],r['view']):r['poses'] for r in records}
    states={}
    out=[]
    for r in cameras:
        case,t=r['case'],r['tick']
        poses=[people[case,t,v] for v in ('front','orbit')]
        bodies=[torso(p) for p in poses[0]]
        stereo=decide(poses,np.array(r['cameras']))
        matched={}
        subjects=states.setdefault(case,{})
        initial=False
        if not subjects and initialize is not None:
            matched=initialize(case,t,poses,stereo,np.array(r['cameras']))
            initial=bool(matched)
        elif not subjects and t<25 and len(bodies)==2:
            delta=np.linalg.norm(bodies[0][0]-bodies[1][0])
            if delta>=(bodies[0][1]+bodies[1][1])/2:
                initial=True
                matched=dict(zip(('A','B'),sorted(range(2),key=lambda i:bodies[i][0][0]),strict=True))
        elif subjects:
            active=[k for k,(stamp,_,_) in subjects.items() if t-stamp<=25]
            costs=[[float(np.linalg.norm(center-subjects[k][1])/subjects[k][2]) for center,_ in bodies] for k in active]
            for a,k in enumerate(active):
                i=nearest(costs[a])
                if i is not None and nearest([row[i] for row in costs])==a:
                    matched[k]=i
        for k,i in matched.items():
            subjects[k]=(t,*bodies[i])
        out.append(dict(case=case,tick=t,initial=initial,matched=matched,stereo=stereo))
    return out
if __name__=='__main__':
    records,cams=[json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    print(json.dumps(track(records['rows'],cams)))
