"""Evaluator only: cast rays to the four measured torso centers against both deformed meshes."""
import json,sys
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
here=Path(__file__).resolve().parent
if '--placement' in sys.argv:here=here/'placement'
scores=json.loads((here/'scores.json').read_text())['results']
out={}
for case,report in scores.items():
    cross=report['crossing_tick']
    cfg=json.loads((here/case/'scene.json').read_text())
    cams={(s['view'],s['tick']):np.linalg.inv(s['world_to_camera_cv'])[:3,3] for s in cfg['shots']}
    rows=[]
    with np.load(here/case/'mesh.npz') as src:
        xyz=src['xyz'];verts=src['vertices'];faces=src['faces'].tolist()
    for t in range(cross-5,cross+6):
        trees=[BVHTree.FromPolygons(p.tolist(),faces,all_triangles=True) for p in verts[t]]
        for v in ('front','orbit'):
            eye=Vector(cams[v,t])
            for who in range(2):
                ownership=[]
                for j in [16,17,1,2]:
                    ray=Vector(xyz[t,who,j])-eye
                    distance=ray.length
                    hits=[]
                    for i,tree in enumerate(trees):
                        _,_,_,d=tree.ray_cast(eye,ray.normalized(),distance)
                        if d is not None:hits.append((d,i))
                    ownership.append(min(hits)[1] if hits else None)
                rows.append(dict(tick=t,view=v,subject=who,first_surface=ownership))
    out[case]=rows
(here/'visibility.json').write_text(json.dumps(out,indent=2)+'\n')
for case,rows in out.items():
    for i in (0,1):
        obs=[r for r in rows if r['view']=='orbit' and r['subject']==i]
        print(case,i,'all four blocked on',sum(all(x==1-i for x in r['first_surface']) for r in obs),'of',len(obs))
