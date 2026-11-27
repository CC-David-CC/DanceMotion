"""Recover visible floor colors from RGB given calibrated cameras and the floor plane."""
import argparse
import json
from pathlib import Path

from floor_palette import bottom_palette

import cv2
import numpy as np

here=Path(__file__).resolve().parent
out=here.parents[1]/"site/8"
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bottom-palette',action='store_true')
parser.add_argument('--rgb-only',action='store_true')
parser.add_argument('--take',choices=['right912small','wave914small'],default='right912small')
parser.add_argument('--target',type=int,choices=range(2,160,4),default=90)
parser.add_argument('--output',type=Path,default=out)
args=parser.parse_args()
capture=here.parent/'page10/gap-wrist/angle/orbit'/args.take
out=args.output
out.mkdir(parents=True,exist_ok=True)

def image(condition,tick):
    path=capture/condition/"rgb/oblique"/f"frame-{tick+1:04}.png"
    pixels=cv2.imread(str(path))
    assert pixels is not None
    return pixels


def floor_to_pixel(tick):
    # z=0 in the calibrated world. Pixel centers match the capture renderer.
    clip=(projection@views[tick])[:,[0,1,3]]
    return np.stack([160*clip[0]+159.5*clip[3],-160*clip[1]+159.5*clip[3],clip[3]])


target=args.target
sources=[0,40,80,120,160]
def floor_features_mask(rgb):
    if args.bottom_palette:
        # Assume the bottom edge predominantly shows floor. Select recurrent color bins.
        return bottom_palette(rgb)
    mask=np.zeros((320,320),np.uint8)
    mask[190:,:100]=1
    mask[190:,220:]=1
    return mask


def rgb_warps():
    transforms={0:np.eye(3)}
    steps=[]
    previous=None
    for tick in range(0,161,4):
        rgb=image("room",tick)
        gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
        if previous is not None:
            corners=cv2.goodFeaturesToTrack(previous,160,.005,4,mask=floor_features_mask(previous_rgb))
            new,ok,_=cv2.calcOpticalFlowPyrLK(previous,gray,corners,None)
            back,reverse,_=cv2.calcOpticalFlowPyrLK(gray,previous,new,None)
            good=(ok.ravel()>0)&(reverse.ravel()>0)&(np.linalg.norm(back-corners,axis=2).ravel()<1)
            start=corners[good].reshape(-1,2)
            end=new[good].reshape(-1,2)
            step,inliers=cv2.findHomography(start,end,cv2.RANSAC,1.5)
            if step is None or inliers.sum()<8:
                raise ValueError(f"Insufficient floor correspondences at {tick}")
            transforms[tick]=step@transforms[tick-4]
            steps.append(int(inliers.sum()))
        previous=gray
        previous_rgb=rgb
    anchors=np.float32([[[20,200],[300,200],[300,300],[20,300]]])
    projected=[cv2.perspectiveTransform(anchors,transforms[t])[0] for t in (target-2,target+2)]
    midpoint=cv2.getPerspectiveTransform(anchors[0],np.mean(projected,axis=0))
    return {t:midpoint@np.linalg.inv(transforms[t]) for t in sources},min(steps)


if args.rgb_only:
    warps,min_inliers=rgb_warps()
    prefix='palette-' if args.bottom_palette else 'rgb-'
else:
    rig=json.loads((capture/"cameras.json").read_text())["views"]["oblique"]
    projection=np.array(rig["projection"])
    views=np.array(rig["world_to_camera"])
    warps={t:floor_to_pixel(target)@np.linalg.inv(floor_to_pixel(t)) for t in sources}
    prefix=''
samples=[]
for tick in sources:
    rgb=image("room",tick)
    # Omit the central dancer region and wall; retain only conservative lower side strips.
    mask=floor_features_mask(rgb)
    if args.bottom_palette:
        cv2.imwrite(str(out/f"palette-source-mask-{tick}.png"),mask*255)
    warp=warps[tick]
    mask=cv2.warpPerspective(mask,warp,(320,320),flags=cv2.INTER_NEAREST)
    color=cv2.warpPerspective(rgb,warp,(320,320),flags=cv2.INTER_NEAREST).astype(float)
    color[mask==0]=np.nan
    samples.append(color)
stack=np.stack(samples)
support=np.isfinite(stack[:,:,:,0]).sum(axis=0)
valid=support>=2
prediction=np.full((320,320,3),32,np.uint8)
prediction[valid]=np.nanmedian(stack[:,valid],axis=0).astype(np.uint8)
cv2.imwrite(str(out/(prefix+"recovered-floor.png")),prediction)
if out!=here.parents[1]/"site/8":
    cv2.imwrite(str(out/(prefix+"floor-support.png")),valid.astype(np.uint8)*255)
# Evaluation begins after writing the prediction. The paired plain rendering isolates the actor.
actual=image("room",target)
background=(image("green",target)==[201,195,188]).all(axis=2)
region=np.indices(background.shape)[0]>=190
scored=valid & region & background
err=np.abs(prediction.astype(float)-actual).mean(axis=2)
report=dict(source_ticks=sources,target_tick=target,supplied="Camera matrices and z=0 floor plane",minimum_views=2,
            held_floor_pixels=int((region&background).sum()),scored_pixels=int(scored.sum()),
            fraction_scored=float(scored.sum()/(region&background).sum()),mean_absolute_rgb_error=float(err[scored].mean()),
            within_five_rgb_levels=float(np.mean(err[scored]<=5)))
assert scored.any() and target not in sources
if args.rgb_only:
    report.update(supplied=("Bottom-edge floor assumption" if args.bottom_palette else "Lower side-strip floor masks")+" and regular tick spacing",tracking_ticks=list(range(0,161,4)),
                  min_inliers_per_step=min_inliers,interpolation_neighbors=[target-2,target+2])
else:
    cv2.imwrite(str(out/"held-floor-view.png"),actual)
(out/(prefix+"floor-appearance.json")).write_text(json.dumps(report,indent=2)+"\n")
print(report)
