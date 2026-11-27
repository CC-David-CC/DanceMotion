"""Freeze geometric decisions from original and retry RGB before reading source wrist errors."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
archive=here/"identity-revision-rehearsal"
out=root/"site/10/review"
sys.path.insert(0,str(root/"observer/single_view"))
from triangulate import reconstruct

review=json.loads((archive/"dancecoach-answer-review.json").read_text())
calibration,=(root/"motiongpt/standing-set/raise-right").glob("*body0.9*-scaled-gains/blender-views/calibration-and-joints.json")
views=json.loads(calibration.read_text())["views"]
cameras={v:{k:c[k] for k in ("world_to_camera","projection","resolution")} for v,c in views.items()}

def examine(interval):
    poses=json.loads((archive/f"{interval}-pose-responses.json").read_text())
    rows=[]
    for frame in review["replay_media"]["intervals"][interval]["frames"]:
        row=dict(frame=frame["frame"])
        rows.append(row)
        pixels={}
        for name,key in [("front",frame["image"]),("oblique",frame["companion"]["image"])]:
            pose=poses[key]
            joints=["right_shoulder","right_elbow","right_wrist"]
            if pose["detected_up_to_two"]==1 and all(j in pose["points"] for j in joints):
                pixels[name]=np.array([pose["points"][j][:2] for j in joints])*pose["size"]
        if len(pixels)!=2:continue
        xyz=reconstruct(pixels,cameras)
        residuals=[]
        for name,camera in cameras.items():
            clip=np.column_stack((xyz,np.ones(3))) @ (np.array(camera["projection"]) @ camera["world_to_camera"]).T
            if (clip[:,3]<=0).any():break
            uv=(1+clip[:,:2]/clip[:,3,None]*[1,-1])*np.array(camera["resolution"])/2
            residuals.append(np.linalg.norm(uv-pixels[name],axis=1))
        if len(residuals)!=2:continue
        row.update(lengths_m=np.linalg.norm(np.diff(xyz,axis=0),axis=1).tolist(),
                   residuals_px=np.max(residuals,axis=0).tolist())
    return rows

original=examine("original")
base=[r["lengths_m"] for r in original if "residuals_px" in r and max(r["residuals_px"])<=5]
if len(base)<3:raise ValueError("Insufficient original arm measurements")
median=np.median(base,axis=0)
retry=examine("retry")
for r in retry:
    if "lengths_m" in r:
        deviation=np.abs(r["lengths_m"]/median-1)
        r.update(max_fractional_deviation=float(max(deviation)),
                 length_pass=bool(max(deviation)<=.20), wrist_reprojection_pass=r["residuals_px"][2]<=5)
media=review["replay_media"]
def image_signature(frame):
    return tuple(hashlib.sha256(media["images"][key].encode()).hexdigest()
                 for key in (frame["image"],frame["companion"]["image"]))
baseline_frames={r["frame"] for r in original if "residuals_px" in r and max(r["residuals_px"])<=5}
signatures={image_signature(f) for f in media["intervals"]["original"]["frames"] if f["frame"] in baseline_frames}
for r,frame in zip(retry,media["intervals"]["retry"]["frames"],strict=True):
    r["same_images_as_original"]=image_signature(frame) in signatures
decisions=dict(unique_baseline_image_pairs=len(signatures),method="Median segment lengths from original pairs with all 3 joints within 5px reprojection. Accept a retry if its wrist passes 5px and each segment is within 20% of its original median. Uses supplied camera calibration.",original=original,median_m=median.tolist(),original_pairs=len(base),retry=retry)
frozen=archive/"arm-length-decisions.json"
frozen.write_text(json.dumps(decisions,indent=2)+"\n")
report=json.loads(frozen.read_text())
reference=json.loads((out/"retry-camera-wrists.json").read_text())
with np.load(calibration.parents[1]/"motion.npz") as m:
    arms=m["positions_y_up"][::10,[17,19,21]]
    report["physical_median_m"]=np.median(np.linalg.norm(np.diff(arms,axis=1),axis=2),axis=0).tolist()
for r,truth in zip(report["retry"],reference["rows"],strict=True):
    assert r["frame"]==truth["front"]["frame"]
    r["wrist_error_range_cm"]=truth.get("model_stereo_error_cm")
    if r["wrist_error_range_cm"] is None:continue
    for name in ("front","oblique"):
        panel=truth[name]
        candidates=np.asarray(views[name]["pixels"])[::10][panel["source_candidates"],20:22,:2]
        distance=np.linalg.norm(candidates-panel["wrist_px"],axis=2)
        r[name+"_nearest_wrist"]=("left" if np.all(distance[:,0]<distance[:,1]) else
                                  "right" if np.all(distance[:,1]<distance[:,0]) else "ambiguous")
for key in ("wrist_reprojection_pass","length_pass"):
    passed=[r for r in report["retry"] if r.get("wrist_reprojection_pass") and r.get(key)]
    print(key,len(passed),sum(r["wrist_error_range_cm"][1]<=10 for r in passed),[r["frame"] for r in passed])
print("Original",len(base),median)
(out/"retry-arm-lengths.json").write_text(json.dumps(report,indent=2)+"\n")
