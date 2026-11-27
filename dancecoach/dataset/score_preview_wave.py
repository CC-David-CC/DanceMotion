"""Test the deployed phone observer against the realized wrist on both preview wave builds."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'evidence/page10'),str(root/'motiongpt/ensemble-pilot')]
from replay_pose_service import infer
from triangulation import triangulate

folder=root/'dataset/preview-wave-60ms'
views=('front','orbit')
def score_views(cap,points):
    resize=np.array([[.75,0,-.125],[0,.75,-.125],[0,0,1]])
    shots=json.loads((cap/'scene.json').read_text())['shots']
    cams={(s['view'],s['tick']):resize@np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3] for s in shots}
    with np.load(cap/'mesh.npz') as mesh:
        truth=mesh['xyz'][:,0,21]
    exact={v:.75*np.load(cap/(v+'-targets.npy'))[:,0,21]-.125 for v in views}
    scores=[]
    for t,target in enumerate(truth):
        oracle=triangulate([(cams[v,t],exact[v][t]) for v in views])
        assert np.linalg.norm(oracle-target)<1e-5
        pair=[(cams[v,t],points[v,t]) for v in views]
        xyz=triangulate(pair) if all(p is not None for _,p in pair) else None
        score=dict(tick=t,pixel_errors={v:float(np.linalg.norm(points[v,t]-exact[v][t])) if points[v,t] is not None else None for v in views},accepted=False)
        if xyz is not None:
            projected=[m@np.append(xyz,1) for m,_ in pair]
            residual=max(float(np.linalg.norm(q[:2]/q[2]-p)) for q,(_,p) in zip(projected,pair))
            score.update(accepted=residual<=3,error_cm=float(100*np.linalg.norm(xyz-target)),residual_px=residual,world_m=xyz.tolist())
        scores.append(score)
    return scores


if __name__=='__main__':
    for build in json.loads((folder/'inventory.json').read_text()):
        cap=root/build['folder']
        dest=cap.parent/'phone-observer'
        dest.mkdir(exist_ok=True)
        observations=[]
        images=[]
        for row in json.loads((cap/'capture.json').read_text()):
            v,t=row['view'],row['tick']
            rgb=dest/f'{v}-{t:02}.jpg'
            with Image.open(cap/v/f'{t:04}.png') as im:
                im.convert('RGB').resize((480,360),Image.Resampling.BOX).save(rgb,quality=90)
            images.append(rgb.read_bytes())
            observations.append(dict(view=v,tick=t,jpeg_sha256=hashlib.sha256(images[-1]).hexdigest()))
        for row,reply in zip(observations,infer(images),strict=True):
            assert 'error' not in reply and reply['size']==[480,360]
            row['reply']=reply
        (dest/'observations.json').write_text(json.dumps(observations)+'\n')
        points={}
        for row in observations:
            reply=row['reply']
            wrist=reply['points'].get('right_wrist') if reply['detected_up_to_two']==1 else None
            points[row['view'],row['tick']]=None if wrist is None else np.array(wrist)*[480,360]
        scores=score_views(cap,points)
        (dest/'scores.json').write_text(json.dumps(scores,indent=2)+'\n')
        print(build['build'],sum(r['accepted'] for r in scores),'accepted,',sum(r['accepted'] and r['error_cm']<=5 for r in scores),'within 5 cm',flush=True)
