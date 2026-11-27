"""Test neutral head-marker calibration independently of the two balance motions."""
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import mujoco as mj
import numpy as np
from scipy.optimize import brentq

from omni_alignment import HERE, MOTION, run
from world_reference import calibrated_head, head_ray, reference


def angle_bounds(model, points):
    chest, neck, head = [model.body("body_"+part) for part in ("chest","neck","head")]
    joint = model.joint("joint_neck")
    # The cone bound requires two rigid links, collinear in the rig's rest pose.
    assert head.parentid == neck.id and neck.parentid == chest.id and head.jntnum == 0
    assert neck.jntnum == 1 and model.jnt_bodyid[joint.id] == neck.id and model.jnt_type[joint.id] == mj.mjtJoint.mjJNT_BALL and model.jnt_limited[joint.id]
    for body in (head,neck):
        np.testing.assert_allclose(body.quat, [1,0,0,0])
        np.testing.assert_allclose(body.pos[:2], 0)
        assert body.pos[2] > 0
    limit = joint.range[1]
    upper, lower = neck.pos[2], head.pos[2]
    rays = head_ray(points)
    theta = np.arccos(np.clip(rays[:,2],-1,1))
    # Equal-length segments with endpoint errors <= e differ in angle by at
    # most 2 asin(e/L). Add the angle allowances for both links.
    def bound(angle):
        if angle <= limit:
            return 0.
        return brentq(lambda e: 2*(np.arcsin(e/upper)+np.arcsin(e/lower))-(angle-limit),0,min(upper,lower))
    errors = np.array([bound(a) for a in theta])
    return dict(peak_required_neck_swing_deg=float(np.rad2deg(theta.max())),
                neck_limit_deg=float(np.rad2deg(limit)), frames=len(theta),
                frames_impossible_at_1cm=int((errors>=.01).sum()), peak_lower_bound_cm=100*errors.max())


def replay(job):
    rig, source, dest, direction = job
    run(rig,source,dest,planted=True,source_stance=False,feedback=False,lqr=False,center=False,
        cartesian=True,motion_contacts=True,head_calibration=direction)


if __name__ == "__main__":
    rows = json.loads((HERE/"omni-balance-qualification.json").read_text())["trials"]
    physical = [r for r in rows if r["balance_action_pass"]]
    rig = MOTION/physical[0]["trial"]/"actuated_model.xml"
    model = mj.MjModel.from_xml_path(str(rig))
    shards = json.loads((HERE.parent/"shards.json").read_text())
    stand, = [r for r in shards if (r["skill"],r["split"],r["build"]) == ("stand","train","baseline")]
    anchor = HERE.parent/"shards"/stand["shard"]/"motion.npz"
    _, standing = reference(model,np.load(anchor)["positions_y_up"],20)
    rays = head_ray(standing)
    direction = rays.mean(axis=0)
    direction /= np.linalg.norm(direction)
    report = dict(calibration=stand["shard"],calibration_sha256=sha256(anchor.read_bytes()).hexdigest(),
                  calibration_frames=len(rays),neutral_ray=direction.tolist(),rig_sha256=sha256(rig.read_bytes()).hexdigest(),
                  neutral_spread_deg=float(np.rad2deg(np.arccos(np.clip(rays@direction,-1,1))).max()), clips=[])
    for bank in ("omni-balance","omni-excerpts"):
        for path in sorted((HERE/bank).glob("*/*/motion.npz")):
            _, points = reference(model,np.load(path)["positions_y_up"],20)
            original = angle_bounds(model,points)
            points[:,13] = calibrated_head(model,points,direction)
            report["clips"].append(dict(source=str(path.parent.relative_to(HERE)),original=original,
                                        calibrated=angle_bounds(model,points)))
    (HERE/"omni-head-screen.json").write_text(json.dumps(report, indent=2)+"\n")
    jobs = []
    for row in physical:
        dest = HERE/"omni-alignment"/(HERE.parents[2]/row["source"]).name
        jobs.append((MOTION/row["trial"],dest/"source",dest/"ik-contacts-head",direction))
    with ProcessPoolExecutor(max_workers=2) as workers:
        list(workers.map(replay,jobs))
