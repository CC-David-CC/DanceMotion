"""Independent first-anchor identification in each camera, followed by calibrated agreement."""
import json
from pathlib import Path
import numpy as np
from observe import observe
from pair_views import associate

def read(path):
    return json.loads(Path(path).read_text())

shots=read('/inputs/views')
anchors=read('/inputs/anchors')
rule=read('/single-rule.json')
views={}
choices={}
for view in ['front','orbit']:
    seq=[s for s in shots if s['view']==view]
    views[view]={s['tick']:s for s in seq}
    seeds=[dict(track=a['track'],tick=a['tick'],front=a[view]) for a in anchors]
    choices[view]={(r['tick'],r['track']):r['one_visible_allowed'] for r in observe(seq,seeds,rule)}
assert choices['front'].keys()==choices['orbit'].keys()
out=[]
for tick,a in sorted(views['front'].items()):
    b=views['orbit'][tick]
    cameras=[np.array(s['K'])@np.array(s['extrinsic'])[:3] for s in (a,b)]
    pairs=associate(a['poses'],b['poses'],cameras)
    reserved=[(s['front'],s['orbit']) for s in anchors if s['tick']==tick]
    current=[]
    for anchor in anchors:
        track=anchor['track']
        if anchor['tick']>=tick:
            continue
        left,right=[choices[v][tick,track] for v in ('front','orbit')]
        both=either=None
        for i,j in pairs:
            if any(i==x or j==y for x,y in reserved):
                continue
            if (left,right)==(i,j):
                both=either=(i,j)
            elif (left==i and right is None) or (right==j and left is None):
                either=(i,j)
        current.append(dict(track=track,tick=tick,front_choice=left,orbit_choice=right,
                            geometric_pairs=pairs,both_views=both,either_view=either))
    for mode in ('both_views','either_view'):
        claims=[r[mode] for r in current]
        for row in current:
            if claims.count(row[mode])>1:
                row[mode]=None
    out.extend(current)
print(json.dumps(out,allow_nan=False))
