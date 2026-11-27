"""Load the withheld reference assignments for both crossing evaluations."""
import json
from pathlib import Path
import sys
import numpy as np

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from reference_assignment import reference_assignment

CASES=[
    ('travel','travel/inputs.json','travel/fixed.json','travel-scenes/travel-two','front'),
    ('orbit','crossing/dense-inputs.json','crossing/fixed-view/dense-decisions.json','crossing-scenes/orbit-two','orbit')]

def score_inputs(case,shots,tracks,scene,cross_view):
    shots=json.loads((root/shots).read_text())
    tracks=json.loads((root/tracks).read_text())
    cap=root/scene/'blender-shared'
    names=json.loads((cap/'report.json').read_text())['joints']
    refs={}
    for view in ['front','orbit']:
        with np.load(cap/(view+'.npz')) as labels:
            xy=labels['uv_px']
            if view==cross_view:
                dx=xy[:,0,0,0]-xy[:,1,0,0]
                crossings=np.flatnonzero(np.sign(dx[1:])!=np.sign(dx[:-1]))+1
                assert len(crossings)==1
                reversal=int(crossings[0])
            for row in shots:
                if row['view']==view:
                    t=row['tick']
                    refs[t,view],_=reference_assignment(row['poses'],xy[t],names)
    anchors={}
    for row in sorted(tracks,key=lambda r:r['tick']):
        if row['state']=='stereo' and row['track'] not in anchors:
            t=row['tick']
            person=refs[t,'front'].get(row['front'])
            anchors[row['track']]=(t,person if person==refs[t,'orbit'].get(row['orbit']) else None)
    return shots,refs,anchors,reversal
