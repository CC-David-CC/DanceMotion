"""Test mirror agreement on the original retry JPEGs without re-encoding their coefficients."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from replay_pose_service import infer

here = Path(__file__).resolve().parent
archive = here/"identity-revision-rehearsal"
root = here.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--jpegtran", default="jpegtran")
args = parser.parse_args()
review_path = archive/"dancecoach-answer-review.json"
review = json.loads(review_path.read_text())
native = json.loads((archive/"retry-pose-responses.json").read_text())
media = review["replay_media"]
keys = sorted(native)
images = []
for key in keys:
    original = base64.b64decode(media["images"][key].split(",")[1])
    image = subprocess.run([args.jpegtran,"-perfect","-flip","horizontal"],input=original,capture_output=True,check=True).stdout
    path = archive/"mirror"/(key+".jpg")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(image)
    images.append(image)
reflected = dict(zip(keys,infer(images),strict=True))
(archive/"mirrored-poses.json").write_text(json.dumps(reflected,separators=(",",":"))+"\n")

def wrist(pose,side):
    point = pose.get("points",{}).get(side+"_wrist")
    if pose["detected_up_to_two"]==1 and point is not None:
        return np.asarray(point[:2])*pose["size"]

calibration,=(root/"motiongpt/standing-set/raise-right").glob("*body0.9*-scaled-gains/blender-views/calibration-and-joints.json")
cams=json.loads(calibration.read_text())["views"]
sys.path.insert(0,str(root/"observer/single_view"))
from triangulate import reconstruct

def candidate(front,oblique):
    point=reconstruct({"front":front,"oblique":oblique},cams)
    residuals=[]
    for v,pixel in (("front",front),("oblique",oblique)):
        camera=cams[v]
        clip=np.array(camera["projection"]) @ camera["world_to_camera"] @ np.r_[point,1.]
        if clip[3]<=0:return None
        uv=(1+clip[:2]/clip[3]*[1,-1])*np.array(camera["resolution"])/2
        residuals.append(float(np.linalg.norm(uv-pixel)))
    return max(residuals),point.tolist()
rows = []
for frame in media["intervals"]["retry"]["frames"]:
    row = dict(frame=frame["frame"])
    for view,item in (("front",frame),("oblique",frame["companion"])):
        key = item["image"]
        a,b = native[key],reflected[key]
        for field in ("code_sha256","model_sha256"):
            assert a["producer"][field]==b["producer"][field]
        assert a["size"]==b["size"]==[320,320]
        first,second = wrist(a,"right"),wrist(b,"left")
        if second is not None:
            second[0] = 319-second[0]
        error = float(np.linalg.norm(first-second)) if first is not None and second is not None else None
        row[view]=dict(mirrored_px=second.tolist() if second is not None else None,disagreement_px=error,
                       agrees=error is not None and error<=4)
    alternatives=[]
    for front_source in ("native","mirrored"):
        for oblique_source in ("native","mirrored"):
            points=[]
            for v,src,item in (("front",front_source,frame),("oblique",oblique_source,frame["companion"])):
                px=wrist(native[item["image"]],"right") if src=="native" else row[v]["mirrored_px"]
                if px is not None:points.append(np.asarray(px))
            if len(points)==2:
                result=candidate(*points)
                if result and result[0]<=5:
                    alternatives.append(dict(sources=[front_source,oblique_source],residual_px=result[0],xyz=result[1]))
    row["best"]=min(alternatives,key=lambda c:c["residual_px"]) if alternatives else None
    rows.append(row)
frozen = archive/"wrist-mirror-decisions.json"
frozen.write_text(json.dumps(rows,indent=2)+"\n")
rows=json.loads(frozen.read_text())
reference=json.loads((root/"site/10/review/retry-camera-wrists.json").read_text())
assert reference["review_sha256"]==hashlib.sha256(review_path.read_bytes()).hexdigest()
with np.load(calibration.parents[1]/"motion.npz") as m:
    truth=m["positions_y_up"][::10,21][:,[0,2,1]]*[1,-1,1]
for r,t in zip(rows,reference["rows"],strict=True):
    assert r["frame"]==t["front"]["frame"]
    if r["best"]:
        errors=100*np.linalg.norm(r["best"]["xyz"]-truth[t["front"]["source_candidates"]],axis=1)
        r["best"]["error_cm"]=[float(min(errors)),float(max(errors))]
    r["native_error_cm"]=t.get("model_stereo_error_cm")
    r["screen_pass"]=t.get("max_reprojection_px",float("inf"))<=5 and all(r[v]["agrees"] for v in ("front","oblique"))
    if all(r[v]["mirrored_px"] is not None for v in ("front","oblique")):
        xyz=reconstruct({v:np.asarray(r[v]["mirrored_px"]) for v in ("front","oblique")},cams)
        errors=100*np.linalg.norm(xyz-truth[t["front"]["source_candidates"]],axis=1)
        r["mirrored_error_cm"]=[float(min(errors)),float(max(errors))]
report=dict(method="Lossless horizontal JPEG reflection, left wrist decoded and reflected back to original image. Compare against native right wrist at 4px in each camera. Screen additionally requires native reprojection within 5px. Also test the positive-depth native/reflected combination with the smallest maximum reprojection error within 5px. Source-state positions used only for scoring.",rows=rows)
(root/"site/10/review/retry-mirror.json").write_text(json.dumps(report,indent=2)+"\n")
for r in rows:
    print(r["frame"],r["screen_pass"],r["native_error_cm"],r.get("mirrored_error_cm"))
