"""Score a frozen RGB detector on the same actuated motion across different bodies."""
import argparse
import json
from pathlib import Path

import numpy as np


def score(archive, pixel_file):
    pixels = np.load(pixel_file)
    with np.load(archive) as data:
        cameras = data["cameras"].tolist()
        projection = data["K"] @ data["cv"]
        xyz = data["xyz"]
    assert pixels.shape == (*projection.shape[:3],22,2) and np.isfinite(pixels).all()
    report = {}
    for names, robust in [(["Fixed","Side"],False), (cameras,False), (cameras,True)]:
        indices = [cameras.index(n) for n in names]
        matrix = projection[:,:,indices,None,:,:]
        uv = pixels[:,:,indices]
        # Solve the calibrated multiview linear system for each joint independently.
        equations = uv[...,None]*matrix[...,2:3,:] - matrix[...,:2,:]
        weights = np.ones(uv.shape[:-1])
        for iteration in range(6 if robust else 1):
            weighted = equations * weights[...,None,None]
            stacked = weighted.transpose(0,1,3,2,4,5).reshape(*uv.shape[:2],22,-1,4)
            v = np.linalg.svd(stacked,full_matrices=False)[2][...,-1,:]
            world = v[...,:3]/v[...,3:]
            if robust and iteration < 5:
                projected = (matrix[...,:3] @ world[:,:,None,:,:,None])[...,0] + matrix[...,3]
                depth = projected[...,2]
                residual = np.linalg.norm(projected[...,:2]/depth[...,None]-uv,axis=-1)
                # Cauchy weights at one detector heatmap cell (6 full-resolution pixels).
                weights = 1 / (np.maximum(abs(depth),1e-6) * np.sqrt(1+(residual/6)**2))
        assert np.isfinite(world).all()
        error = np.linalg.norm(world-xyz[None],axis=-1)
        arm = (np.linalg.norm(xyz[:,16:18]-xyz[:,18:20],axis=-1) +
               np.linalg.norm(xyz[:,18:20]-xyz[:,20:22],axis=-1))
        wrists = error[:,:,20:22]
        report["+".join(names) + (" (robust)" if robust else "")] = dict(left_right_mean_cm=(100*wrists.mean((0,1))).tolist(),
            left_right_p95_cm=(100*np.percentile(wrists,95,axis=(0,1))).tolist(),
            left_right_mean_fraction_of_arm=(wrists/arm).mean((0,1)).tolist(),
            all_joints_mean_cm=float(100*error.mean()),frames_per_room=len(xyz))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("pixels",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(score(args.archive,args.pixels),indent=2)+"\n")
