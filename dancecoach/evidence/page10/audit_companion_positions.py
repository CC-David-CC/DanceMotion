"""Compare each exported camera JPEG with its own source panel and projected MuJoCo arm."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

here = Path(__file__).resolve().parent
archive = here/"identity-revision-rehearsal"
root = here.parents[1]
review = json.loads((archive/"dancecoach-answer-review.json").read_text())
poses = json.loads((archive/"retry-pose-responses.json").read_text())
audit = json.loads((archive/"retry-landmarks.json").read_text())
assert hashlib.sha256((archive/"dancecoach-answer-review.json").read_bytes()).hexdigest()==audit["source_sha256"]
source = root/"site/10/raise-right-two-views.mp4"
assert hashlib.sha256(source.read_bytes()).hexdigest()==json.loads((here/"identity-revision-browser.json").read_text())["source_sha256"]
calibration, = (root/"motiongpt/standing-set/raise-right").glob("*body0.9*-scaled-gains/blender-views/calibration-and-joints.json")
rig = json.loads(calibration.read_text())
decoded = subprocess.check_output(["ffmpeg","-v","error","-i",str(source),"-f","rawvideo","-pix_fmt","bgr24","-"])
video = np.frombuffer(decoded,np.uint8).reshape(-1,640,320,3).astype(np.int16)
sys.path.insert(0,str(root/"observer/single_view"))
from triangulate import reconstruct

with np.load(calibration.parents[1]/"motion.npz") as motion:
    np.testing.assert_allclose(rig["time_s"],motion["time_s"])
    world = motion["positions_y_up"][::10,21][:,[0,2,1]]*[1,-1,1]
reference_uv = {name:np.asarray(cam["pixels"])[::10,21,:2] for name,cam in rig["views"].items()}
np.testing.assert_allclose(reconstruct(reference_uv,rig["views"]),world,atol=1e-4)
times = np.asarray(rig["time_s"])[::10]
timing = json.loads((archive/"dancecoach-room-timing.json").read_text())
draws = [{r["frame"]:r["draw_ms"] for r in cam} for cam in timing["observations"]]
media = review["replay_media"]
rows = []
for frame,classification in zip(media["intervals"]["retry"]["frames"],audit["rows"],strict=True):
    assert frame["frame"]==classification["primary_frame"]
    pair = dict(time_s=frame["time_s"],gap_ms=frame["companion"]["gap_ms"],clock_bound_ms=frame["companion"]["error_ms"])
    for v,(item,name,status) in enumerate([(frame,"front","primary"),(frame["companion"],"oblique","companion")]):
        key = item["image"]
        pose = poses[key]
        assert item["frame"]==classification[status+"_frame"]
        data = base64.b64decode(media["images"][key].split(",")[1])
        image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        costs = np.abs(video[:,v*320:(v+1)*320]-image).mean(axis=(1,2,3))
        indices = np.flatnonzero(costs<=costs.min()+.25)
        best = int(costs.argmin())
        projected = np.asarray(rig["views"][name]["pixels"])[::10,21,:2]
        assert len(projected)==len(costs)
        obs = pose["points"].get("right_wrist") if pose["detected_up_to_two"]==1 else None
        estimate = np.asarray(obs[:2])*pose["size"] if obs is not None else None
        errors = np.linalg.norm(projected[indices]-estimate,axis=1) if estimate is not None else None
        pair[name]=dict(frame=item["frame"],image=key,jpeg_sha256=hashlib.sha256(data).hexdigest(),status=classification[status],best_source=best,
                        source_candidates=indices.tolist(),best_rgb_mae=float(costs.min()),
                        wrist_px=estimate.tolist() if estimate is not None else None,
                        nearest_source_wrist_px=projected[best].tolist(),
                        error_range_px=[float(errors.min()),float(errors.max())] if errors is not None else None)
    rows.append(pair)
# Compare ideal pixels and model estimates against the primary image's source state.
def bounds(values):
    return [float(np.min(values)),float(np.max(values))]

oblique_samples = {r["oblique"]["frame"]:r["oblique"] for r in rows}
ordered = sorted((draws[1][seq],sample) for seq,sample in oblique_samples.items())
for r in rows:
    front,oblique = r["front"],r["oblique"]
    a,b = np.meshgrid(front["source_candidates"],oblique["source_candidates"],indexing="ij")
    a,b = a.ravel(),b.ravel()
    exact = reconstruct(dict(front=reference_uv["front"][a],oblique=reference_uv["oblique"][b]),rig["views"])
    r["source_offset_ms"] = bounds(1000*(times[b]-times[a]))
    r["ideal_stereo_error_cm"] = bounds(100*np.linalg.norm(exact-world[a],axis=1))
    def estimated_error(other_uv):
        xyz = reconstruct(dict(front=np.array(front["wrist_px"]),oblique=np.array(other_uv)),rig["views"])
        return bounds(100*np.linalg.norm(xyz-world[a],axis=1))
    if front["wrist_px"] is None or oblique["wrist_px"] is None:continue
    r["model_stereo_error_cm"] = estimated_error(oblique["wrist_px"])
    xyz = reconstruct({v:np.array(r[v]["wrist_px"]) for v in ("front","oblique")},rig["views"])
    residuals = []
    for v,cam in rig["views"].items():
        clip = np.array(cam["projection"]) @ cam["world_to_camera"] @ np.r_[xyz,1.]
        uv = (1+clip[:2]/clip[3]*[1,-1])*np.array(cam["resolution"])/2
        residuals.append(float(np.linalg.norm(uv-r[v]["wrist_px"])))
    r["max_reprojection_px"] = max(residuals)
    t = draws[0][front["frame"]]
    before = [s for s in ordered if s[0]<=t]
    after = [s for s in ordered if s[0]>t]
    if not before or not after:continue
    t0,l = before[-1]
    t1,h = after[0]
    if t1-t0>500 or l["wrist_px"] is None or h["wrist_px"] is None:continue
    weight = (t-t0)/(t1-t0)
    interp = (1-weight)*np.array(l["wrist_px"])+weight*np.array(h["wrist_px"])
    r["interpolated"] = dict(frames=[l["frame"],h["frame"]],bracket_ms=t1-t0,
                             stereo_error_cm=estimated_error(interp))
only = [r["oblique"] for r in rows if r["front"]["status"]!="measurable" and r["oblique"]["status"]=="measurable"]
assert len(only)==audit["complementary"]
report=dict(method="Each saved JPEG independently matched to its own 35 source panels by mean absolute color difference. Wrist error range spans all source panels within 0.25 intensity levels of the minimum. This is an image-match tolerance, not a statistical confidence interval. Positions use top-left pixels of the 320px panel. Model results frozen before comparison.",source_video_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),review_sha256=audit["source_sha256"],calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(),rows=rows)
(root/"site/10/review/retry-camera-wrists.json").write_text(json.dumps(report,indent=2)+"\n")
print("Complementary",len(only),"distinct camera 2 frames",len(set(r["frame"] for r in only)),"within 10px for all candidates",sum(r["error_range_px"][1]<=10 for r in only),"best-case misses",sum(r["error_range_px"][0]>10 for r in only))
print("Ranges",[(r["frame"],[round(e,1) for e in r["error_range_px"]]) for r in only])
