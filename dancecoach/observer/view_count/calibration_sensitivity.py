"""Perturb one camera's reported calibration while preserving RGB, true motion and reference view."""
from pathlib import Path
import json
import numpy as np
from score import fuse

HERE = Path(__file__).resolve().parent
CASES = {"reference":0, "pitch_deg":2, "height_m":.05, "focal_fraction":.05, "pose_lag_frames":4}


def supplied_calibration(k, cv, case, offset):
    k,cv = k.copy(),cv.copy()
    moving = cv[:,:,1]
    if case=="pitch_deg":
        a = np.deg2rad(offset)
        # Rotation about optical camera x, preserving the world optical centre.
        pitch = np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
        cv[:,:,1] = pitch @ moving
    elif case=="height_m":
        moving[...,3] -= moving[...,2]*offset
    elif case=="focal_fraction":
        k[:,:,1,0,0] *= 1+offset
        k[:,:,1,1,1] *= 1+offset
    elif case=="pose_lag_frames":
        cv[:,:,1] = cv[:,np.maximum(np.arange(cv.shape[1])-offset,0),1]
    return k,cv


def estimate(pixels, depth, k, cv):
    homogeneous = np.concatenate((pixels,np.ones_like(pixels[...,:1])),axis=-1)
    ray = np.linalg.solve(k,homogeneous[...,None])[...,0]
    pred = np.concatenate((ray[...,:2]/ray[...,2:],depth[...,None]),axis=-1)
    return fuse(pred[...,None,:],cv)[...,0,:]


def metrics(pose,truth,reference):
    error = 100*np.linalg.norm(pose-truth[None],axis=-1)
    shift = 100*np.linalg.norm(pose-reference,axis=-1)
    return dict(mean_error_cm=float(error.mean()),p95_error_cm=float(np.percentile(error,95)),
                mean_shift_cm=float(shift.mean()),p95_shift_cm=float(np.percentile(shift,95)))


def run(archive,side):
    wrist = 20 if side=="left" else 21
    with np.load(archive) as f:
        names = f["cameras"].tolist()
        truth = f["xyz"][:,wrist]
        cv,k = f["cv"],f["K"]
    base = np.load(HERE/"orbit-heatmap"/f"{side}-camera.npy")
    pixels = np.load(HERE/"orbit-heatmap"/f"{side}-pixels.npy")
    scores={}
    for moving in ("Moving","WideOrbit","Handheld"):
        if moving not in names:
            continue
        indices = [names.index("Fixed"),names.index(moving)]
        transform,intrinsic = cv[:,:,indices],k[:,:,indices]
        xyz = np.einsum("rtcab,tb->rtca",transform[...,:3],truth)+transform[...,3]
        projected = (intrinsic @ xyz[...,None])[...,0]
        oracle_pixels = projected[...,:2]/projected[...,2:]
        rows={}
        for method,uv,z in (("RGB",pixels[:,:,indices,wrist],base[:,:,indices,wrist,2]),
                            ("exact",oracle_pixels,xyz[...,2])):
            reference = estimate(uv,z,intrinsic,transform)
            if method=="exact":
                np.testing.assert_allclose(reference,np.broadcast_to(truth,reference.shape),atol=3e-6)
            for case,magnitude in CASES.items():
                offsets = (magnitude,) if case in ("reference","pose_lag_frames") else (-magnitude,magnitude)
                for offset in offsets:
                    ki,ci=supplied_calibration(intrinsic,transform,case,offset)
                    pred=estimate(uv,z,ki,ci)
                    rows.setdefault(method,{})[f"{case} {offset:+g}"]=metrics(pred,truth,reference)
        scores[f"Fixed+{moving}"]=rows
    return scores


if __name__=="__main__":
    out=HERE/"calibration-sensitivity.json"
    left=HERE.parents[1]/"dataset/prompt-studio/left-test-461/eight/packed.npz"
    out.write_text(json.dumps({"left":run(left,"left"),"right":run(HERE/"held-out.npz","right")},indent=2)+"\n")
