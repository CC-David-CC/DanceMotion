"""Assign oblique wrists to frozen front detections using two-camera reprojection."""
import hashlib
import json
from pathlib import Path
import numpy as np

folder = Path(__file__).resolve().parent/'composed-half-speed'
camera_file = folder/'camera-matrices.json'
detections = folder/'vitpose-native.json'
cams = json.loads(camera_file.read_text())
rows = json.loads(detections.read_text())['rows']
names = ['front','oblique']
points, confidence, matrices = [], [], []
for view in names:
    stream = [r for r in rows if r['view']==view]
    assert [r['tick'] for r in stream] == list(range(len(stream)))
    points.append(np.array([r['poses'][0]['points'][9:11] for r in stream]))
    confidence.append(np.array([r['poses'][0]['scores'][9:11] for r in stream]))
    cam = cams[view]
    assert cam['resolution']==[320,320]
    matrices.append(np.asarray(cam['projection']) @ np.asarray(cam['world_to_camera']))


def triangulate(pair):
    equations = []
    for uv, m in zip(pair, matrices):
        ndc = (uv/320-.5)*[2,-2]
        equations.extend(ndc[...,axis,None]*m[3]-m[axis] for axis in range(2))
    homogeneous = np.linalg.svd(np.stack(equations,axis=-2))[2][...,-1,:]
    homogeneous /= homogeneous[...,3:4]
    residuals = []
    for uv,m in zip(pair, matrices):
        clip = homogeneous @ m.T
        reprojection = (clip[...,:2]/clip[...,3:4]*[.5,-.5]+.5)*320
        error = np.linalg.norm(reprojection-uv,axis=-1)
        residuals.append(np.where(clip[...,3]>0,error,np.inf))
    return homogeneous[...,:3], np.stack(residuals,axis=-1)


direct, direct_error = triangulate(points)
swapped, swap_error = triangulate([points[0], points[1][:,::-1]])
# Preserve the original association unless all four wrist detections clear the cutoff.
eligible = (np.stack(confidence)>=.2).all(axis=(0,2))
swap = eligible & ((swap_error**2).sum(axis=(1,2)) < (direct_error**2).sum(axis=(1,2)))
selected = np.where(swap[:,None,None], swapped, direct)
error = np.where(swap[:,None,None],swap_error,direct_error)
valid = (confidence[0][:,1]>=.2) & (confidence[1][:,1]>=.2)
np.savez_compressed(folder/'matched-wrists.npz',right=selected[:,1],original=direct[:,1],swap=swap,eligible=eligible,
                    valid=valid,consistent=valid & (error[:,1].max(axis=1)<=3),
                    original_consistent=valid & (direct_error[:,1].max(axis=1)<=3),
                    detector_sha256=hashlib.sha256(detections.read_bytes()).hexdigest(),
                    calibration_sha256=hashlib.sha256(camera_file.read_bytes()).hexdigest())
