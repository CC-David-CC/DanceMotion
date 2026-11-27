"""Sweep a slow leftward torso lean on the free-root Step 66 rig."""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0, str(root / 'tools/mujoco_step36'))
from posture_control import GAINS

model = mj.MjModel.from_xml_path(str(root / 'data/mujoco_step66/actuated_model.xml'))
dofs, gains = [], []
for index in range(model.nu):
    joint, axis = model.actuator(index).name.removeprefix('torque_').rsplit('_', 1)
    dofs.append(int(model.joint('joint_' + joint).dofadr[0]) + int(axis))
    gains.append(GAINS[joint.split('_')[-1]][0])
assert min(dofs) >= 6
geom_group = {i: next((side for side in ('left', 'right')
                       if model.geom(i).name.startswith('sole_' + side)), 'other')
              for i in range(model.ngeom)}
floor = model.geom('floor').id
right_geoms = [i for i, group in geom_group.items() if group == "right"]
results = []
for degrees, release in [(n, 4.) for n in (0, 10, 20, 30, 40)] + [(40, 3.), (40, 3.25), (40, 3.5)]:
    data = mj.MjData(model)
    target = model.qpos0.copy()
    error = np.zeros(model.nv)
    samples = []
    for step in range(round(7 / model.opt.timestep)):
        ramp = np.clip((data.time - 0.5) / 2, 0, 1)
        if data.time >= release:
            ramp = np.clip((release + 2 - data.time) / 2, 0, 1)
        half = -np.deg2rad(degrees) * ramp**2 * (3 - 2*ramp) / 2
        address = int(model.joint('joint_lumbar').qposadr[0])
        target[address:address+4] = [np.cos(half), 0, np.sin(half), 0]
        mj.mj_differentiatePos(model, error, 1, data.qpos, target)
        data.ctrl[:] = gains * error[dofs]
        mj.mj_step(model, data)
        if step % 10 == 9:
            mj.mj_forward(model, data)
            load = dict(left=0., right=0., other=0.)
            for index, contact in enumerate(data.contact):
                if floor in contact.geom:
                    geom = next(g for g in contact.geom if g != floor)
                    wrench = np.zeros(6)
                    mj.mj_contactForce(model, data, index, wrench)
                    load[geom_group[geom]] += wrench[0]
            clearance = min(mj.mj_geomDistance(model, data, floor, g, 2., None) for g in right_geoms)
            samples.append([data.time, data.qpos[2], load['left'], load['right'], load['other'], clearance])
    time, height, left, right, other, clearance = np.array(samples).T
    tail = time > 6.0001
    hold = (time > release - 0.4999) & (time < release + 0.0001)
    results.append(dict(release_s=release, lumbar_target_deg=degrees, min_height_m=height.min(),
                        hold_min_clearance_m=clearance[hold].min(),
                        hold_max_clearance_m=clearance[hold].max(),
                        final_second_left_share=left[tail].sum()/max(1,(left+right)[tail].sum()),
                        final_second_right_mean_N=right[tail].mean(), max_other_N=other.max()))
(folder / 'weight-transfer-return.json').write_text(json.dumps(results, indent=2)+'\n')
