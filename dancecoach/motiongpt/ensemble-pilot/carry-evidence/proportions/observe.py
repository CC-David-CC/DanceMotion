"""Reidentify a fixed-view torso from its projected segment lengths at the first stereo anchor."""
import json
import math
import statistics
import sys
from pathlib import Path

def lengths(pose,segments):
    result={}
    for segment in segments:
        ends=segment.split('-')
        values=[]
        for side in ('left','right'):
            a,b=(pose.get(side+'_'+name) for name in ends)
            if a and b and (length:=math.dist(a,b))>1:
                values.append(length)
        if values:
            result[segment]=statistics.median(values)
    return result

def observe(views,anchors,rule):
    records=[]
    for view in views:
        tick=view['tick']
        bodies=[lengths(p,rule['segments']) for p in view['poses']]
        current=[]
        for anchor in anchors:
            if tick<anchor['tick']:
                continue
            if tick==anchor['tick']:
                anchor['lengths']=bodies[anchor['front']]
                continue
            distances=[]
            for i,body in enumerate(bodies):
                shared=anchor['lengths'].keys() & body.keys()
                if len(shared)>=rule['min_shared_segments']:
                    errors=[abs(math.log(body[k]/anchor['lengths'][k])) for k in shared]
                    distances.append((statistics.median(errors),i))
            distances.sort()
            choice=None
            if distances and distances[0][0]<=rule['max_median_log_length_error'] and len(distances)==len(bodies):
                if len(distances)==1 or distances[1][0]-distances[0][0]>=rule['min_runner_up_margin']:
                    choice=distances[0][1]
            current.append(dict(tick=tick,track=anchor['track'],distances=distances,choice=choice))
        choices=[r['choice'] for r in current]
        for row in current:
            choice=row.pop('choice')
            if choice is not None and (choices.count(choice)>1
                                       or any(a['tick']==tick and a['front']==choice for a in anchors)):
                choice=None
            row['one_visible_allowed']=choice
            row['two_distinguishable']=choice if len(bodies)>=2 else None
        records.extend(current)
    return records

if __name__=='__main__':
    print(json.dumps(observe(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),allow_nan=False))
