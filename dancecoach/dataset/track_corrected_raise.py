"""Test a single supplied wrist mark per view with causal optical flow on archived JPEGs."""
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import cv2
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'observer/single_view'))
from triangulate import reconstruct

folder=here/'raise-471-projections'
cases=('rgb','skin','rgb-wide','skin-wide','rgb-50hz')
views=('cam-0488','cam-0662')
seed=np.load(folder/'arm-projections.npz')['world_arm_xyz_m'][0,2].copy()
cv2.setNumThreads(2)

def calibration(case):
    cameras={}
    for name in views:
        cap=json.loads((folder/(case+'-samples')/name/'capture.json').read_text())
        w,h=cap['design']['resolution_px']
        cameras[name]=dict(resolution=[480,round(480*h/w)],projection=cap['projection'],
                           world_to_camera=cap['samples'][0]['world_to_camera'])
    return cameras

def project(point,camera):
    clip=np.asarray(camera['projection'])@camera['world_to_camera']@np.r_[point,1.]
    return (1+clip[:2]/clip[3]*[1,-1])*np.asarray(camera['resolution'])/2

def observe(case,cam,initial):
    # The observer receives pixels and one initial mark, with no subsequent corrections.
    frames=sorted((folder/(case+'-samples')/cam).glob('*.jpg'))
    mark=np.asarray(initial,dtype=np.float32).reshape(1,1,2)
    prior=None
    rows=[]
    for p in frames:
        image=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
        error=None
        if prior is not None and mark is not None:
            candidate,ok,_=cv2.calcOpticalFlowPyrLK(prior,image,mark,None)
            back,ok_back,_=cv2.calcOpticalFlowPyrLK(image,prior,candidate,None)
            error=float(np.linalg.norm(mark-back))
            x,y=candidate.ravel()
            good=ok.item() and ok_back.item() and error<=1.5 and 0<=x<image.shape[1] and 0<=y<image.shape[0]
            mark=candidate if good else None
        rows.append(dict(frame=int(p.stem[6:])-1,xy=None if mark is None else mark.ravel().tolist(),
                         roundtrip_px=error))
        prior=image
    return rows

# Encode dense captures exactly as in the sparse trial, and verify all shared inputs.
for cam in views:
    dense=folder/'rgb-50hz-samples'/cam
    manifest=json.loads((dense/'capture.json').read_text())
    assert len(manifest['samples'])==270
    for sample in manifest['samples']:
        path=dense/sample['filename']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sample['sha256']
        jpg=path.with_suffix('.jpg')
        with Image.open(path) as im:
            im=im.convert('RGB')
            im.thumbnail((480,480),Image.Resampling.LANCZOS)
            im.save(jpg,format='JPEG',quality=75)
        sparse=folder/'rgb-samples'/cam/jpg.name
        if sparse.exists():assert jpg.read_bytes()==sparse.read_bytes()
frozen={}
for case in cases:
    cams=calibration(case)
    frozen[case]={v:observe(case,v,project(seed,cams[v])) for v in views}
pred=folder/'corrected-flow.json'
pred.write_text(json.dumps(dict(initialization='Exact simulated wrist projection at frame 0, in each camera.',
                               observer='OpenCV '+cv2.__version__+' pyramidal LK; permanent stop on failed return track or >1.5 px round-trip error.',
                               observations=frozen),indent=2)+'\n')

truth=np.load(folder/'arm-projections.npz')['world_arm_xyz_m'][:,2]
results={}
for case in cases:
    cams=calibration(case)
    rows=[]
    for a,b in zip(*frozen[case].values(),strict=True):
        t=a['frame']
        assert t==b['frame']
        if not t or a['xy'] is None or b['xy'] is None:continue
        inputs={v:np.array(r['xy']) for v,r in zip(views,(a,b))}
        xyz=reconstruct(dict(front=inputs[views[0]],oblique=inputs[views[1]]),
                        dict(front=cams[views[0]],oblique=cams[views[1]]))
        residual=max(np.linalg.norm(project(xyz,cams[v])-inputs[v]) for v in views)
        positive=all((np.asarray(c['world_to_camera'])@np.r_[xyz,1.])[2]<0 for c in cams.values())
        rows.append(dict(frame=t,error_cm=float(np.linalg.norm(xyz-truth[t])*100),
                         stationary_mark_error_cm=float(np.linalg.norm(seed-truth[t])*100),
                         reprojection_px=float(residual),accepted=bool(positive and residual<=3),xyz_m=xyz.tolist()))
    kept=[r for r in rows if r['accepted']]
    accurate_frames={r['frame'] for r in kept if r['error_cm']<=5}
    last_verified=0
    for row in frozen[case][views[0]][1:]:
        if row['frame'] not in accurate_frames:break
        last_verified=row['frame']
    failed=next((r['frame'] for r in kept if r['error_cm']>5),None)
    results[case]=dict(unseeded_samples=len(frozen[case][views[0]])-1,last_contiguous_5cm_s=last_verified/50,paired=len(rows),accepted=len(kept),
                       within_5cm=sum(r['error_cm']<=5 for r in kept),first_accepted_over_5cm=failed,
                       median_error_cm=float(np.median([r['error_cm'] for r in kept])) if kept else None,
                       median_static_cm=float(np.median([r['stationary_mark_error_cm'] for r in kept])) if kept else None,
                       rows=rows)
    print(case,{k:v for k,v in results[case].items() if k!='rows'})
common_frames={row['frame'] for row in frozen['rgb'][views[0]] if row['frame']!=0}
for case in ('rgb','rgb-50hz'):
    common=[r for r in results[case]['rows'] if r['frame'] in common_frames and r['accepted']]
    results[case]['matched_samples']=dict(expected=len(common_frames),accepted=len(common),
        within_5cm=sum(r['error_cm']<=5 for r in common),accepted_frames=[r['frame'] for r in common],
        median_cm=float(np.median([r['error_cm'] for r in common])) if common else None)
    print(case,results[case]['matched_samples'])
(folder/'corrected-flow-scores.json').write_text(json.dumps(dict(frozen_sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),
    stereo_gate='positive depth and <=3 pixel reprojection error per camera',cases=results),indent=2)+'\n')
