"""Triangulate the existing RGB wrist detections with independently recovered focal lengths."""
from pathlib import Path
import json
import cv2
import numpy as np
from recover_focal import recover

here = Path(__file__).resolve().parent
room = here.parent/"single_view/moving-sweep/marked-room"
fixed = room/"fixed-oblique"
survey = np.array(json.loads((fixed/"survey.json").read_text())["points"])
cal = recover(fixed,survey)
np.savez_compressed(here/"fixed-recovered-focal.npz",**cal)
with np.load(here/"recovered-focal.npz") as f:
    moving = dict(f)
cutoff = max(cal["cutoff"],moving["cutoff"])
frames = np.intersect1d(cal["frame"],moving["frame"])
frames = frames[frames>=cutoff]
points = []
projections = []
for camera, observations in ((moving,room/"marked-predictions.npy"),(cal,fixed/"predictions.npy")):
    indices = np.searchsorted(camera["frame"],frames)
    projections.append([camera["K"]@np.column_stack((cv2.Rodrigues(rt[:3])[0],rt[3:])) for rt in camera["rt"][indices]])
    # The stored detector labels use raster edge coordinates; component centroids use pixel centres.
    points.append(np.load(observations)[frames-1,3]-.5)
world = []
for a,b,u,v in zip(*projections,*points):
    p = cv2.triangulatePoints(a,b,u[:,None],v[:,None]).ravel()
    p /= p[3]
    assert (a@p)[2]>0 and (b@p)[2]>0
    world.append(p[:3])
np.savez_compressed(here/"recovered-pair-wrist.npz",frames=frames,world_m=world)
trial=here.parents[1]/"motiongpt/standing-set/held-out-raises/raise-right/standing-controller-50hz-d450-world-arms2x"
with np.load(trial/"motion.npz") as sim:
    truth = sim["positions_y_up"][frames-1,21][:,[0,2,1]]*[1,-1,1]
err=np.linalg.norm(world-truth,axis=-1)*100
result=dict(frames=len(frames),fixed_focal_px=cal["K"][0,0],moving_focal_px=moving["K"][0,0],
            mean_wrist_cm=err.mean(),p95_wrist_cm=np.percentile(err,95))
with np.load(fixed/"fusion.npz") as baseline:
    # Use the identical frames for the archived supplied-focal reconstruction.
    np.testing.assert_array_equal(baseline["frames"],np.arange(len(baseline["frames"]))+1)
    original=baseline["world_m"][frames-1,3]
    result["previous_mean_cm"]=float((np.linalg.norm(original-truth,axis=1)*100).mean())
(here/"recovered-pair-wrist.json").write_text(json.dumps(result,indent=2)+"\n")
