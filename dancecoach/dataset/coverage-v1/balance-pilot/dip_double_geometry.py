"""Prepare camera geometry for double lifts passing the direction, support and tracking checks."""
from pathlib import Path
import sys
import json
import mujoco as mj
import numpy as np
from dart_capture import BODIES, SLOTS, RigSkin, SkinGirth, faces, skin
from omni_replay_guides import digest

root=Path(sys.argv[1])
rows=[]
for take in json.loads((root/'two-forward-holds.json').read_text()):
    if not (take['support_ok'] and take['tracking_peak_mm']<10 and len(take['holds'])==2 and all(h['passes'] for h in take['holds'])):
        continue
    trial=root/take['size']
    assert digest(trial/'native-poses.npz')==take['trajectory_sha256']
    rig=Path(json.loads((trial/'report.json').read_text())['rig'])
    model=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    profile=json.loads((rig/'report.json').read_text())
    surface=RigSkin(model,articulated=True,fit_crown=True)
    girth=SkinGirth(arm=profile['arm_radius_ratio'])
    with np.load(trial/'trajectory.npz') as trace,np.load(trial/'native-poses.npz') as native:
        t=trace['time_s']; xyz=trace['actual'];q=trace['qpos']
        np.testing.assert_allclose(t,np.arange(1151)/50,atol=1e-10)
        np.testing.assert_array_equal(q,native['qpos'][::40])
    pose=np.zeros((len(t),22,3));pose[:,SLOTS]=xyz
    vertices=[];crowns=[]
    for points,state in zip(pose,q,strict=True):
        vertices.append(skin(points,profile['body_scale'],girth=girth,rigid_vertices=surface.pose(state)))
        crowns.append(surface.crown_z)
    vertices=np.asarray(vertices,np.float32)
    visual=vertices[:,surface.head_mask,2].max(axis=1)
    error=float(np.max(np.abs(visual-crowns)))
    assert error<.01 and np.isfinite(vertices).all()
    out=root/'camera-captures'/take['size'];out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'geometry.npz',vertices=vertices,faces=faces,xyz=xyz,time_s=t,joint_names=BODIES,
                        physical_crown_z_m=crowns,visual_crown_z_m=visual)
    rows.append(dict(size=take['size'],frames=len(t),vertices_per_frame=vertices.shape[1],native_sha256=take['trajectory_sha256'],
                     geometry_sha256=digest(out/'geometry.npz'),max_crown_difference_mm=1000*error))
(root/'geometry-check.json').write_text(json.dumps(rows,indent=2)+'\n')
