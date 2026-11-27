"""Input: camera matrices, 2D poses and a frozen protocol. Output: per-pair decisions."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from pair_views import associate, intersect


def geometry(cameras,pixels,noise):
    world=intersect(cameras,pixels)
    if world is None:return None
    errors=[]
    for camera,point in zip(cameras,pixels):
        uv=camera@np.r_[world,1.]
        errors.append(float(np.linalg.norm(uv[:2]/uv[2]-point)))
    # Linearize the actual triangulator with respect to the four observed pixel coordinates.
    columns=[]
    for axis in range(4):
        delta=np.zeros((2,2))
        delta.flat[axis]=.01
        left=intersect(cameras,pixels-delta)
        right=intersect(cameras,pixels+delta)
        if left is None or right is None:break
        columns.append((right-left)/.02)
    sd=float(noise*np.linalg.svd(np.array(columns),compute_uv=False)[0]) if len(columns)==4 else None
    return world.tolist(),max(errors),sd


def accept(rule,residual,sd):
    if 'max_reprojection_px' in rule and residual>rule['max_reprojection_px']:return False
    if 'max_position_sd_m' in rule and (sd is None or sd>rule['max_position_sd_m']):return False
    return True


def run(shots,protocol):
    frames={}
    for s in shots:
        frames.setdefault(s['tick'],{})[s['view']]=(np.asarray(s['K'])@np.asarray(s['extrinsic'])[:3],s['poses'])
    rows=[]
    for tick,views in frames.items():
        for a,b in combinations(sorted(views),2):
            cams=[views[a][0],views[b][0]]
            left,right=views[a][1],views[b][1]
            for i,j in associate(left,right,cams):
                for wrist in ['left_wrist','right_wrist']:
                    if wrist not in left[i] or wrist not in right[j]:continue
                    geom=geometry(cams,np.array([left[i][wrist],right[j][wrist]]),protocol['pixel_noise_sd'])
                    if geom is None:continue
                    pos,residual,sd=geom
                    rows.append(dict(tick=tick,views=[a,b],detection_ids=[i,j],wrist=wrist,world_m=pos,
                                     max_reprojection_px=residual,position_sd_m=sd,
                                     accepted=[r['name'] for r in protocol['rules'] if accept(r,residual,sd)]))
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path);parser.add_argument('protocol',type=Path)
    args=parser.parse_args()
    result=run(json.loads(args.inputs.read_text()),json.loads(args.protocol.read_text()))
    print(json.dumps(dict(protocol_sha256=hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
                          input_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),rows=result),allow_nan=False))
