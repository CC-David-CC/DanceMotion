"""Track the box in each camera before checking continuity of their stereo association."""
import json,sys
from collections import defaultdict
from pathlib import Path

def iou(a,b):
    area=1
    for axis in (0,1):
        area*=max(0,min(a[axis]+a[axis+2],b[axis]+b[axis+2])-max(a[axis],b[axis]))
    return area/(a[2]*a[3]+b[2]*b[3]-area)

def best(values):
    ranked=sorted(enumerate(values),key=lambda x:-x[1])
    if ranked and ranked[0][1]>=.5 and (len(ranked)==1 or ranked[0][1]-ranked[1][1]>=.15):
        return ranked[0][0]
    return None

def track_views(manifest):
    tracks={}
    for r in sorted(manifest,key=lambda r:(r['case'],r['view'],r['tick'])):
        case,v,t=r['case'],r['view'],r['tick']
        previous=tracks.get((case,v,t-1),[])
        oldboxes=[item[0] for item in previous]
        new=r['boxes']
        predecessors=[best([iou(a,b) for a in oldboxes]) for b in new]
        successors=[best([iou(a,b) for b in new]) for a in oldboxes]
        items=[]
        for i,p in enumerate(predecessors):
            track=previous[p][1] if p is not None and successors[p]==i else (t,i)
            items.append((new[i],track,tuple(r['origins'][i])))
        tracks[case,v,t]=items
    return tracks

if __name__=='__main__':
    boxes,pairs=[json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    tracks=track_views(boxes)
    results=[]
    active=defaultdict(dict)
    for r in sorted(pairs,key=lambda r:(r['case'],r['tick'])):
        case,t=r['case'],r['tick']
        current={}
        for i,j in r['pairs']:
            a,b=[tracks[case,v,t][n] for v,n in [('front',i),('orbit',j)]]
            key=a[1],b[1]
            first,left,right=active[case].get(key,(t,set(),set()))
            left.add(a[2]);right.add(b[2])
            current[key]=first,left,right
            results.append(dict(case=case,tick=t,pair=[i,j],tracks=key,start=first,age=t-first+1,
                                distinct_seeds=[len(left),len(right)]))
        active[case]=current
    print(json.dumps(results))
