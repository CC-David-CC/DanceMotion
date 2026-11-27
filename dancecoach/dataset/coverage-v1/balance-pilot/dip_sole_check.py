"""Compare visible shoe heights with the native collision meshes at every camera time."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from omni_alignment import HERE
from omni_support_wrench import sole_vertices
from omni_replay_guides import digest


def check(folder):
    m=mj.MjModel.from_xml_path(str(folder/'actuated_model.xml'))
    d=mj.MjData(m)
    sides=['left','right']
    meshes=[sole_vertices(m,s) for s in sides]
    with np.load(HERE.parents[2]/'fixtures/cesium-man/skin.npz') as s:
        bones=s['names'].tolist()
        masks=[s['weights'][:,[bones.index(f'leg_joint_{label}_{j}') for j in (3,5)]].sum(1)>.45 for label in ('L','R')]
    with np.load(folder/'geometry.npz') as g,np.load(folder/'trajectory.npz') as trace:
        t=g['time_s']
        np.testing.assert_array_equal(trace['time_s'],t)
        v=g['vertices']
        visual=np.stack([v[:,mask,2].min(1) for mask in masks],axis=1)
        q=trace['qpos']
        idx=np.maximum(0,np.rint(t/m.opt.timestep).astype(int)-1)
        loads=trace['load_N'][idx,:2]
    physical=np.empty_like(visual,dtype=float)
    for i,pose in enumerate(q):
        d.qpos[:]=pose
        mj.mj_kinematics(m,d)
        for side,parts in enumerate(meshes):
            physical[i,side]=min((vertices@d.geom_xmat[g].reshape(3,3)[2]+d.geom_xpos[g,2]).min() for g,vertices in parts.items())
    path=folder/'shoe-clearance.npz'
    np.savez_compressed(path,time_s=t,shoe_sides=sides,skin_min_z_m=visual,collision_min_z_m=physical,
                        preceding_step_normal_load_N=loads,initial_forward_step_load=True)
    error=1000*(visual-physical)
    rows=[]
    for i,side in enumerate(sides):
        k=np.abs(error[:,i]).argmax()
        rows.append(dict(side=side,visual_minus_physical_range_mm=[float(error[:,i].min()),float(error[:,i].max())],
                         max_abs_error_time_s=float(t[k]),visible_minimum_z_mm=float(1000*visual[:,i].min()),
                         physical_minimum_z_mm=float(1000*physical[:,i].min()),
                         different_30mm_clearance_classification_frames=int(((visual[:,i]>=.03)!=(physical[:,i]>=.03)).sum())))
    result=dict(frames=len(t),geometry_sha256=digest(folder/'geometry.npz'),heights_sha256=digest(path),shoes=rows)
    (folder/'shoe-clearance.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    print(check(p.parse_args().folder)['shoes'])
