"""Link anonymous crop detections by torso displacement in original image pixels."""
import json
from pathlib import Path
import sys
import numpy as np

def link(records, retain_ticks=0, prefer_established=False):
    frames={}
    for row in records:
        stream,offset=row['stream'].split('-')
        frame=frames.setdefault((stream,row['tick']),[])
        for pose in row['poses']:
            torso=np.array(pose)[[11,12,23,24]]
            torso[:,0]+=int(offset)
            if (torso[:,2]>=.5).sum()>=3:
                frame.append(torso)
    tracks={}
    observations={}
    next_id=0
    output=[]
    for (stream,tick),candidates in sorted(frames.items()):
        poses=[]
        for torso in sorted(candidates,key=lambda t:-t[:,2].mean()):
            if all(np.linalg.norm(torso[:,:2]-other[:,:2],axis=1).mean()>12 for other in poses):
                poses.append(torso)
        previous=tracks.get(stream,[])
        pairs=[]
        for identifier,old,last_tick in previous:
            if tick-last_tick>10+retain_ticks:
                continue
            for j,new in enumerate(poses):
                valid=(new[:,2]>=.5)&(old[:,2]>=.5)
                if valid.sum()>=2:
                    distance=np.linalg.norm(new[valid,:2]-old[valid,:2],axis=1).mean()
                    if distance<=18:
                        pairs.append((prefer_established and observations[identifier]<3,distance,identifier,j))
        assigned={}
        for _,distance,identifier,j in sorted(pairs):
            if j not in assigned and identifier not in assigned.values():
                assigned[j]=identifier
        current=[]
        for j,torso in enumerate(poses):
            if j not in assigned:
                next_id+=1
                assigned[j]=next_id
            observations[assigned[j]]=observations.get(assigned[j],0)+1
            current.append((assigned[j],torso,tick))
        tracks[stream]=current+[item for item in previous if item[0] not in assigned.values() and tick-item[2]<=retain_ticks]
        output.append(dict(stream=stream,tick=tick,tracks=[dict(id=i,torso=t.tolist()) for i,t,_ in current]))
    return output

if __name__=='__main__':
    records=json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(link(records, int(sys.argv[3]) if len(sys.argv)>3 else 0, "--prefer-established" in sys.argv[4:]),indent=2)+'\n')
