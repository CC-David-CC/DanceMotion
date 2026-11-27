"""Recover shared focal length and per-frame poses from six surveyed room markers."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from recover_marked_room import detect, pose


def recover(folder, points):
    paths = sorted(folder.glob("frame-*.png"))
    h,w = cv2.imread(str(paths[0])).shape[:2]
    rows = [(int(p.stem.split("-")[1]),detect(p)) for p in paths]
    cutoff = rows[len(rows)//2][0]
    valid = [(frame,dots) for frame,dots in rows if dots is not None]
    fit_rows = [(frame,dots) for frame,dots in valid if frame < cutoff][::5]
    def intrinsics(f):
        return np.array([[f,0,(w-1)/2],[0,f,(h-1)/2],[0,0,1.]])
    def cost(f):
        k = intrinsics(f)
        errors = []
        for _,dots in fit_rows:
            rt = pose(points,dots,k)
            uv = cv2.projectPoints(points,rt[:3],rt[3:],k,None)[0][:,0]
            errors.append(uv-dots)
        return np.mean(np.square(errors))
    result = minimize_scalar(cost,method="bounded",bounds=(.4*w,4*w))
    if not result.success:
        raise RuntimeError(result.message)
    k = intrinsics(result.x)
    poses = [pose(points,dots,k) for _,dots in valid]
    return dict(K=k,frame=np.array([i for i,_ in valid]),rt=np.array(poses),cutoff=cutoff,
                fit_frames=np.array([i for i,_ in fit_rows]),total=len(paths))


def main():
    folder = HERE.parent/"single_view/moving-sweep/marked-room"
    survey = folder/"survey.json"
    frozen = recover(folder,np.asarray(json.loads(survey.read_text())["points"]))
    np.savez_compressed(HERE/"recovered-focal.npz",**frozen)
    rows = {r["frame"]:np.array(r["world_from_camera"]) for r in json.loads((folder/"camera-and-labels.json").read_text())}
    angles,centers = [],[]
    for frame,rt in zip(frozen["frame"],frozen["rt"]):
        if frame < frozen["cutoff"]:
            continue
        rotation = cv2.Rodrigues(rt[:3])[0]
        expected = rows[frame]
        difference = rotation @ expected[:3,:3] @ np.diag([1,-1,-1])
        angles.append(np.degrees(Rotation.from_matrix(difference).magnitude()))
        centers.append(100*np.linalg.norm(-rotation.T@rt[3:] - expected[:3,3]))
    actual = json.loads(survey.read_text())["focal_px"]
    report = dict(estimated_focal_px=frozen["K"][0,0],reference_focal_px=actual,
                  relative_error_percent=100*(frozen["K"][0,0]/actual-1),frames=frozen["total"],
                  detected=len(frozen["frame"]),focal_fit_frames=len(frozen["fit_frames"]),
                  evaluated_poses=len(angles),mean_angle_deg=np.mean(angles),p95_angle_deg=np.percentile(angles,95),
                  mean_camera_center_cm=np.mean(centers),p95_camera_center_cm=np.percentile(centers,95))
    (HERE/"recovered-focal.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
