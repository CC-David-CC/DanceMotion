"""Run with Python, MuJoCo and NumPy to verify the 600 ms knee-dip opening."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--pelvis-head", action="store_true", help="Run the experimental pelvis and head feedback trial")
args = parser.parse_args()

root = Path(__file__).resolve().parent
model = mj.MjModel.from_xml_path(str(root / "actuated_model.xml"))
data = mj.MjData(model)
with np.load(root / "opening-refit.npz") as fitted:
    poses = fitted["qpos"]
with np.load(root / "opening-source.npz") as source:
    targets = source["generated"]
    names = source["landmarks"]
with np.load(root / "refit-replay-600ms.npz") as recorded:
    torque = recorded["planned_torque_nm"]
    times = recorded["plan_time_s"]
    expected_error = recorded["error_mm"]
    expected_load = recorded["load_N"]

ids = [model.body("body_" + name).id for name in names]
dofs = []
for motor in range(model.nu):
    joint, axis = model.actuator(motor).name.removeprefix("torque_").rsplit("_", 1)
    dofs.append(model.joint("joint_" + joint).dofadr.item() + int(axis))

dt = model.opt.timestep
steps_per_key = round((times[1] - times[0]) / dt)
np.testing.assert_allclose(np.diff(times), steps_per_key * dt)
data.qpos[:] = poses[0]
mj.mj_forward(model, data)
errors = []
loads = []
floor = model.geom("floor").id
for step in range((len(poses) - 1) * steps_per_key):
    key, offset = divmod(step, steps_per_key)
    fraction = offset / steps_per_key
    duration = steps_per_key * dt
    velocity = np.empty(model.nv)
    mj.mj_differentiatePos(model, velocity, duration, poses[key], poses[key + 1])
    desired = poses[key].copy()
    mj.mj_integratePos(model, desired, velocity, fraction * duration)
    displacement = np.empty(model.nv)
    mj.mj_differentiatePos(model, displacement, 1, data.qpos, desired)
    feedforward = (1 - fraction) * torque[key] + fraction * torque[key + 1]
    control = feedforward + 100 * displacement[dofs] + 3 * (velocity[dofs] - data.qvel[dofs])
    if args.pelvis_head:
        goal = (1 - fraction) * targets[key] + fraction * targets[key + 1]
        speed = (targets[key + 1] - targets[key]) / duration
        jacobians = {}
        for name in ("pelvis", "left_ankle", "right_ankle", "head", "chest"):
            jacobian = np.zeros((3, model.nv))
            mj.mj_jacBody(model, data, jacobian, None, model.body("body_" + name).id)
            jacobians[name] = jacobian
        pelvis = names.tolist().index("pelvis")
        force = 500 * (goal[pelvis] - data.xpos[ids[pelvis]])
        force += 50 * (speed[pelvis] - jacobians["pelvis"] @ data.qvel)
        for ankle in ("left_ankle", "right_ankle"):
            relative = jacobians["pelvis"] - jacobians[ankle]
            control += 0.5 * relative[:, dofs].T @ force
        head, chest = (names.tolist().index(name) for name in ("head", "chest"))
        relative = jacobians["head"] - jacobians["chest"]
        offset = goal[head] - goal[chest] - (data.xpos[ids[head]] - data.xpos[ids[chest]])
        force = 1500 * offset + 75 * (speed[head] - speed[chest] - relative @ data.qvel)
        control += relative[:, dofs].T @ force
    data.ctrl[:] = np.clip(control, *model.actuator_forcerange.T)
    mj.mj_step(model, data)
    load = np.zeros(3)
    for index, contact in enumerate(data.contact):
        if floor not in contact.geom:
            continue
        other = contact.geom2 if contact.geom1 == floor else contact.geom1
        name = model.geom(other).name
        bucket = 0 if name.startswith("sole_left") else 1 if name.startswith("sole_right") else 2
        wrench = np.empty(6)
        mj.mj_contactForce(model, data, index, wrench)
        load[bucket] += wrench[0]
    loads.append(load)
    mj.mj_forward(model, data)
    fraction += 1 / steps_per_key
    target = (1 - fraction) * targets[key] + fraction * targets[key + 1]
    errors.append(1000 * np.linalg.norm(data.xpos[ids] - target, axis=1))

if args.pelvis_head:
    with np.load(root / "pelvis-head-replay.npz") as comparison:
        expected_error = comparison["error_mm"]
        expected_load = comparison["load_N"]
np.testing.assert_allclose(errors, expected_error, atol=1e-5)
np.testing.assert_allclose(loads, expected_load, atol=1e-4)
frame, landmark = np.unravel_index(np.argmax(errors), np.shape(errors))
print(f"Verified {len(errors)} steps. Peak {errors[frame][landmark]:.3f} mm "
      f"at {names[landmark]}, {(frame + 1) * dt:.3f} s.")
