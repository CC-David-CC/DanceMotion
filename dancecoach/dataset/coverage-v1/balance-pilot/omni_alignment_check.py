"""Compare identical source clips, rig bytes and source clock across controller trials."""
import argparse
import hashlib
import json

import mujoco as mj
import numpy as np

from omni_alignment import HERE, MOTION
from pose_admission import first_pose_violation
from world_reference import SLOTS, calibrated_head, head_ray, reference, sample


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peak_cm(points, target):
    return 100*np.linalg.norm(points-target,axis=-1).max()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--chest",type=float,default=0.)
args = parser.parse_args()
variant = f"-chest{args.chest:g}" if args.chest else ""
driven = "neck_and_chest" if args.chest else "neck_driven"
rows = json.loads((HERE/"omni-balance-qualification.json").read_text())["trials"]
calibration = HERE/"omni-alignment/neutral-head.json"
neutral = json.loads(calibration.read_text())["neutral_ray"]
result = []
for row in rows:
    if not row["balance_action_pass"]:
        continue
    src = HERE.parents[2]/row["source"]
    old = MOTION/row["trial"]
    new_record = json.loads((old.parents[2]/("omni-neck-261139"+variant)/old.parent.name/"admission.json").read_text())
    new = MOTION/new_record["physics"]["trial"]
    rig = old/"actuated_model.xml"
    assert digest(rig) == digest(new/"actuated_model.xml")
    m = mj.MjModel.from_xml_path(str(rig))
    t, target = reference(m, np.load(src/"motion.npz")["positions_y_up"], json.loads((src/"generation.json").read_text())["fps"])
    updated = target.copy()
    updated[:,13] = calibrated_head(m,target,neutral)
    modes = {}
    for name, folder in [("original",old),(driven,new)]:
        report = json.loads((folder/"report.json").read_text())
        assert report["target_sha256"] == digest(src/"motion.npz")
        if name==driven:
            assert report["neck_target"]["calibration_sha256"] == digest(calibration)
        with np.load(folder/"motion.npz") as trial:
            ticks = trial["time_s"]
            actual = trial["positions_y_up"][:,SLOTS][...,[0,2,1]]*[1,-1,1]
            violation = first_pose_violation(m,mj.MjData(m),trial["realized_qpos"],ticks)
        expected = sample(t,updated,ticks)
        original = sample(t,target,ticks)
        local_angle = np.rad2deg(np.arccos(np.clip((head_ray(actual)*head_ray(expected)).sum(1),-1,1)))
        inside = ticks<=t[-1]
        offset = actual-expected
        k = int(np.argmax(np.linalg.norm(offset[:,13],axis=1)))
        decomposition = dict(time_s=ticks[k],pelvis_m=offset[k,0].tolist(),
                             neck_relative_to_pelvis_m=(offset[k,12]-offset[k,0]).tolist(),
                             head_relative_to_neck_m=(offset[k,13]-offset[k,12]).tolist())
        modes[name] = dict(trial=str(folder.relative_to(MOTION)),frames=len(ticks),first_frame_s=float(ticks[0]),
                           peak_head_error_components_xyz=decomposition,
                           head_swing_rms_during_original_interval_deg=np.sqrt(np.mean(local_angle[inside]**2)),
                           world_max_during_original_interval_cm=peak_cm(actual[inside],expected[inside]),
                           initial_world_max_cm=peak_cm(actual[0],expected[0]),world_max_cm=peak_cm(actual,expected),
                           original_target_world_max_cm=peak_cm(actual,original),head_world_max_cm=peak_cm(actual[:,13],expected[:,13]),
                           final_world_max_cm=peak_cm(actual[-1],expected[-1]),chest_relative_head_swing_rms_deg=np.sqrt(np.mean(local_angle**2)),
                           chest_relative_head_swing_peak_deg=local_angle.max(),sole_only=report["integrated_floor_support"],
                           first_pose_violation=violation)
        if name=="original":
            old_ticks = ticks
        else:
            np.testing.assert_allclose(ticks,old_ticks,rtol=0,atol=1e-10)
    physics = new_record["physics"]
    hold = physics["stance"][row["stance"]]["upright_within_15deg"]
    load = np.load(new/"floor-loads-1ms.npz")
    step_s = float(load["timestep_s"])
    forces = load["loads_N"]
    side = int(row["stance"]=="right")
    native_hold = False
    if hold["interval_s"]:
        lo,hi = np.rint(np.array(hold["interval_s"])/step_s).astype(int)
        native_hold = bool((forces[lo:hi,side]>0).all() and (forces[lo:hi,1-side]==0).all())
    action = bool(physics["stance"][row["stance"]]["physics_pass"] and hold["duration_s"]>=2 and native_hold
                  and ((forces[:,:2].sum(1)>0)&(forces[:,2]==0)).all())
    fits = {}
    for method in ["ik","ik-contacts","ik-contacts-head"]:
        folder = HERE/"omni-alignment"/src.name/method
        r = json.loads((folder/"report.json").read_text())
        a = np.load(folder/"trajectory.npz")
        fits[method]=dict(initial_world_max_cm=peak_cm(a["actual"][0],a["generated"][0]),
                          peak_fit_cm=r["fit"]["peak_cm"],world_max_cm=r["generated_tracking"]["peak_cm"],
                          sole_only_steps=r["sole_only_steps"],steps=r["steps"],nonsole_floor_steps=int((a["load_N"][:,2]>0).sum()))
    result.append(dict(source=str(src.relative_to(HERE)),source_sha256=digest(src/"motion.npz"),rig_sha256=digest(rig),
                       whole_body_fits=fits,controllers=modes,baseline_upright_hold_s=row["upright_hold_s"],
                       neck_driven_upright_hold_s=hold["duration_s"],returned=physics["ended_double_support"],
                       balance_action_pass=action,training_eligible=bool(action and modes[driven]["world_max_cm"]<1 and
                                                                       modes[driven]["first_pose_violation"] is None)))
(HERE/"omni-alignment"/("results"+variant+".json")).write_text(json.dumps(result,indent=2)+"\n")
