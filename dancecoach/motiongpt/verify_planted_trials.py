"""Independently replay saved joint coordinates and check motion and tracking gates."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from pose_admission import first_pose_violation, standing_reference, knee_stance_keys
from run_standing_suite import measure
from world_reference import BODIES, SLOTS, reference, sample


def verify(report, skill=None):
    r=json.loads(report.read_text())
    rig=Path(r["rig"])/"actuated_model.xml"
    model=mj.MjModel.from_xml_path(str(rig))
    data=mj.MjData(model)
    ids=[model.body("body_"+name).id for name in BODIES]
    skill=skill or report.parent.parent.name
    with np.load(report.with_name("trajectory.npz")) as f:
        # Reconstruct the complete expected path from source and planned qpos
        # without reading any simulated positions, forces or contact labels.
        src=Path(r["source"])
        hz=json.loads((src/"generation.json").read_text())["fps"]
        with np.load(src/"motion.npz") as raw:
            raw_pose=raw["positions_y_up"]
            source_action=measure(skill,raw_pose)
            times,generated=reference(model,raw_pose,hz)
        times/=r["playback_speed"]
        hz*=r["playback_speed"]
        standing_reference(model,data,r.get("stance_knee_rad",0.))
        neutral=data.xpos[ids].copy()
        keys=np.broadcast_to(neutral,generated.shape).copy()
        for shoulder,elbow,wrist in ((14,16,18),(15,17,19)):
            keys[:,[elbow,wrist]]=neutral[shoulder]+generated[:,[elbow,wrist]]-generated[:,shoulder,None]
        if r.get("knee_bend"):
            keys=knee_stance_keys(model,ids,generated)
        if r["hold"]: keys[:]=keys[0].copy()
        keys[:,:,2]+=r["installation_vertical_shift_m"]
        q=f["source_qpos"]
        key_fk=[]
        for pose in q:
            data.qpos[:]=pose
            mj.mj_kinematics(model,data)
            key_fk.append(data.xpos[ids].copy())
        ticks=f["time_s"]
        delta=np.zeros(model.nv)
        planned=[]
        planned_q=[]
        for t in ticks:
            j=min(int(t*hz),len(q)-1)
            mj.mj_differentiatePos(model,delta,1/hz,q[j],q[min(j+1,len(q)-1)])
            data.qpos[:]=q[j]
            mj.mj_integratePos(model,data.qpos,delta,t-times[j])
            mj.mj_kinematics(model,data)
            planned.append(data.xpos[ids].copy())
            planned_q.append(data.qpos.copy())
        expected=np.array(planned)+sample(times,keys-np.array(key_fk),ticks)
        if not r["arm_phrase"]:
            expected=sample(times,generated,ticks)
            expected[:,:,2]+=r["installation_vertical_shift_m"]
        assert np.allclose(expected,f["expected"],rtol=0,atol=1e-8)
        xyz=[]
        for pose in f["qpos"]:
            data.qpos[:]=pose
            mj.mj_kinematics(model,data)
            xyz.append(data.xpos[ids].copy())
        xyz=np.array(xyz)
        assert np.allclose(xyz,f["actual"],rtol=0,atol=1e-8)
        assert np.array_equal(f["landmarks"],BODIES)
        assert np.allclose(np.diff(f["time_s"]),.02)
        e=np.linalg.norm(xyz-f["expected"],axis=2)*100
        generated_world=sample(times,generated,ticks)
        generated_world[:,:,2]+=r["installation_vertical_shift_m"]
        np.testing.assert_allclose(generated_world,f["generated"],rtol=0,atol=1e-7)
        src=np.linalg.norm(xyz-generated_world,axis=2)*100
        peak=float(e.max())
        assert abs(peak-r["tracking"]["peak_cm"])<1e-6
        loads=f["load_N"]
        support=bool(np.all(loads[:,:2].sum(axis=1)>0) and np.all(loads[:,2]==0))
        pose=np.zeros((len(xyz),22,3))
        pose[:,SLOTS]=xyz[:,:,[0,2,1]]*[1,1,-1]
        motion=measure(skill,pose)
        torque=f["force_nm"]
        limit=np.where(torque>=0,model.actuator_forcerange[:,1],-model.actuator_forcerange[:,0])
        if not model.actuator_forcelimited.all() or (abs(torque)>limit+1e-8).any():
            raise ValueError("An actuator has an unspecified or exceeded torque limit")
        actuator=int(np.argmax((abs(torque)/limit).max(axis=0)))
        violations={}
        for name,poses,clock in (("planned_keys",q,times),("planned_frames",planned_q,ticks),("realized_frames",f["qpos"],ticks)):
            issue=first_pose_violation(model,data,poses,clock)
            if issue:
                violations[name]=issue
        accepted=peak<1 and support and source_action["action_pass"] and motion["action_pass"] and motion["in_place"] and not violations
        return dict(trial=str(report.parent),pose_violations=violations,skill=skill,build=report.parent.name,profile=report.parents[2].name,
                    rig_sha256=hashlib.sha256(rig.read_bytes()).hexdigest(),
                    peak_cm=peak,final_cm=float(e[-1].max()),generated_peak_cm=float(src.max()),
                    generated_final_cm=float(src[-1].max()),source_action=source_action,motion=motion,sole_support=support,
                    peak_sampled_torque_Nm=float(abs(torque).max()),peak_torque_fraction=float((abs(torque)/limit).max()),
                    most_loaded_actuator=model.actuator(actuator).name,
                    generated_motion_passed=bool(accepted and src.max()<1 and r["playback_speed"]==1.),
                    frames=len(xyz),steps=len(loads),passed=bool(accepted))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    rows=[verify(r) for r in sorted(args.root.glob("articulated-*/*/*/report.json"))]
    (args.root/"verified-planted.json").write_text(json.dumps(rows,indent=2)+"\n")
    accepted=[dict(trial=r["trial"], target="planted_plan", trajectory=r["trial"]+"/trajectory.npz",
                   label_array="actual", rig_sha256=r["rig_sha256"]) for r in rows if r["passed"]]
    (args.root/"admitted-performances.json").write_text(json.dumps(accepted,indent=2)+"\n")
    print(sum(r["passed"] for r in rows),"/",len(rows))
