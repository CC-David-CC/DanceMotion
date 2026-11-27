"""Score original-clock motion and native sole loads for the same OmniControl balance takes."""
import argparse
import json
from hashlib import sha256

import mujoco as mj
import numpy as np

from omni_alignment import HERE, MOTION
from pose_admission import first_pose_violation
from world_reference import BODIES, SLOTS, calibrated_head, reference, sample


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def intervals(t, mask, dt):
    """Half-open intervals. A threshold crossing lies between consecutive samples."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[float(t[a]),float(t[b]) if b<len(t) else float(t[-1]+dt)] for a,b in edges.reshape(-1,2)]


def markers(t, heights, dt):
    rise = (heights-heights[0]).min(axis=1)
    spans = [v for v in intervals(t,rise>=.03,dt) if v[1]-v[0]>=.2-1e-9]
    return dict(spans_s=spans,peak_rise_cm=100*float(rise.max()))


def inspect(folder,source_t,source_xyz,target,original,baseline_hash,info,model,stance):
    stats = json.loads((folder/"report.json").read_text())
    assert stats["target_sha256"]==digest(folder.parent/"motion.npz")==baseline_hash
    assert digest(folder/"actuated_model.xml")==info["physics"]["rig_sha256"]
    saved = np.load(folder/"motion.npz")
    t = saved["time_s"]
    dt = 1/stats["capture_hz"]
    np.testing.assert_allclose(np.diff(t),dt,rtol=0,atol=1e-9)
    free = 1-stance
    distal=[7+free,10+free]
    actual=saved["positions_y_up"][:,SLOTS][...,[0,2,1]]*[1,-1,1]
    observed = markers(t,actual[:,distal,2],dt)
    requested = markers(source_t,source_xyz[:,distal,1],1/stats["source_hz"])
    assert len(requested["spans_s"])==1
    error_s=None
    if len(observed["spans_s"])==1:
        error_s=(np.array(observed["spans_s"][0])-requested["spans_s"][0]).tolist()
    expected = sample(source_t,target,t)
    errors=np.linalg.norm(actual-expected,axis=2)
    peak_tick,peak_joint=np.unravel_index(errors.argmax(),errors.shape)
    during=t<=source_t[-1]
    relative = actual[:,0]-actual[0,0]-(expected[:,0]-expected[0,0])
    load_file=np.load(folder/"floor-loads-1ms.npz")
    loads=load_file["loads_N"]
    native_dt=float(load_file["timestep_s"])
    assert len(loads)==stats["steps"]
    support=(loads[:,stance]>0)&(loads[:,free]==0)&(loads[:,2]==0)
    flight=intervals(np.arange(len(loads))*native_dt,support,native_dt)
    trial=info["physics"]
    side=trial["stance"][("left","right")[stance]]
    hold=side["upright_within_15deg"]
    native_hold=False
    if hold["interval_s"]:
        lo,hi=np.rint(np.array(hold["interval_s"])/native_dt).astype(int)
        native_hold=bool(support[lo:hi].all())
    sole_only=((loads[:,:2].sum(1)>0)&(loads[:,2]==0))
    passed=bool(hold["duration_s"]>=2 and native_hold and side["physics_pass"] and sole_only.all())
    violation=first_pose_violation(model,mj.MjData(model),saved["realized_qpos"],t)
    return dict(trial=str(folder.relative_to(MOTION)),source_foot=requested,sim_foot=observed,sim_minus_source_crossings_s=error_s,
                qualified_crossing_errors_s=error_s if passed and stats["lift_gate"]["opened_s"] is not None else None,
                target_onset_s=stats["lift_gate"]["target_onset_s"],gate_open_s=stats["lift_gate"]["opened_s"],
                timing=stats.get("source_timing"),single_support_intervals_200ms=[i for i in flight if i[1]-i[0]>=.2],
                upright_hold=hold,ended_on_both_feet=trial["ended_double_support"],balance_action_pass=passed,
                sole_only_steps=int(sole_only.sum()),steps=len(loads),first_pose_violation=violation,
                calibrated_world_max_cm=100*errors.max(),peak_joint=BODIES[peak_joint],peak_time_s=float(t[peak_tick]),calibrated_final_max_cm=100*errors[-1].max(),
                original_world_max_cm=100*np.linalg.norm(actual-sample(source_t,original,t),axis=2).max(),
                pelvis_path_rms_during_source_cm=100*np.sqrt(np.mean(np.sum(relative[during]**2,axis=1))),
                training_eligible=bool(passed and violation is None and errors.max()<.01))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant",default="source-time")
    parser.add_argument("--trunk-bank",action="store_true")
    parser.add_argument("--build",choices=["mri-baseline","mri-small","mri-large"],default="mri-baseline")
    args=parser.parse_args()
    if args.build!="mri-baseline" and not args.trunk_bank:
        parser.error("Only the trunk bank contains paired proportion trials")
    origin=json.loads((HERE/"omni-alignment/results-chest0.6.json").read_text())
    calibration=json.loads((HERE/"omni-alignment/neutral-head.json").read_text())
    first_baseline=MOTION/origin[0]["controllers"]["neck_and_chest"]["trial"]
    base_bank=first_baseline.parents[1]
    variants={"baseline":base_bank,args.variant:base_bank.with_name(base_bank.name+"-"+args.variant)}
    output=HERE/"omni-alignment"
    if args.trunk_bank:
        output=HERE/"omni-trunk-physics"
        checked=json.loads((output/"verification.json").read_text())
        origin=[]
        for row in checked:
            mid=row["support_checks"][1]
            if mid["positive_normal_ticks"]==mid["source_ticks"] and mid["pressure_outside_stance_foot_ticks"]==0:
                origin.append(row)
        bank=variants[args.variant]
        variants={args.variant:bank.with_name(bank.name+"-trunk")}
    rows=[]
    for item in origin:
        src=HERE/item["source"]
        sha=digest(src/"motion.npz")
        if "source_sha256" in item:
            assert sha==item["source_sha256"]
        xyz=np.load(src/"motion.npz")["positions_y_up"]
        fps=json.loads((src/"generation.json").read_text())["fps"]
        runs={}
        for name,bank in variants.items():
            record=bank/(src.name+"-"+args.build)/"admission.json"
            info=json.loads(record.read_text())
            folder=MOTION/info["physics"]["trial"]
            xml=folder/"actuated_model.xml"
            if args.build=="mri-baseline":
                assert digest(xml)==item["rig_sha256"]
            else:
                archived=json.loads((HERE/"physics-check.json").read_text())
                previous,=[r["physics"] for r in archived if r["build"]==args.build]
                assert digest(xml)==previous["rig_sha256"]==digest(MOTION/previous["trial"]/"actuated_model.xml")
            model=mj.MjModel.from_xml_path(str(xml))
            t,original=reference(model,xyz,fps)
            target=original.copy()
            target[:,13]=calibrated_head(model,target,calibration["neutral_ray"])
            runs[name]=inspect(folder,t,xyz,target,original,sha,info,model,int(info["stance"]=="right"))
        rows.append(dict(source=item["source"],rig_sha256=digest(xml),build=args.build,source_sha256=sha,runs=runs))
    suffix="" if args.build=="mri-baseline" else "-"+args.build
    (output/("timing-"+args.variant+suffix+".json")).write_text(json.dumps(rows,indent=2)+"\n")
