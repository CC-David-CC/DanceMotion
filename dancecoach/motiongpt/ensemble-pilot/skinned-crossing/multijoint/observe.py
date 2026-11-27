"""Use only the supplied camera matrices and detector predictions to check candidate pairs."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/".."/".."))
from pair_views import intersect,associate,TORSO
def decide(poses,cams):
    torsos=[[dict(zip(TORSO,[p['points'][j] for j in (5,6,11,12)],strict=True)) for p in stream] for stream in poses]
    results=[]
    for a,b in associate(*torsos,cams):
        pair=[poses[0][a],poses[1][b]]
        joints=[]
        for j in (7,8,9,10,13,14,15,16):
            if min(p['scores'][j] for p in pair)<.2:continue
            pixels=[p['points'][j] for p in pair]
            xyz=intersect(cams,pixels)
            if xyz is None:continue
            rays=[cam@np.r_[xyz,1.] for cam in cams]
            err=max(np.linalg.norm(ray[:2]/ray[2]-uv) for ray,uv in zip(rays,pixels))
            if err<=3:joints.append(j)
        results.append(dict(pair=[a,b],joints=joints,accepted=len(joints)>=3 and min(joints)<=10 and max(joints)>=13))
    return results

if __name__=='__main__':
    inputs,cameras=[json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    poses={(r['case'],r['view'],r['tick']):r['poses'] for r in inputs['rows']}
    out=[]
    for r in cameras:
        seq=[poses[r['case'],v,r['tick']] for v in ['front','orbit']]
        out.append(dict(case=r['case'],tick=r['tick'],candidates=decide(seq,np.array(r['cameras']))))
    print(json.dumps(out))
