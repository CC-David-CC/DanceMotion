"""Compare swings at matched source times and separately score physical balance on each rig."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from omni_alignment import HERE,MOTION
from omni_timing_check import digest
from world_reference import SLOTS,reference,calibrated_head,sample

BASE = "source-time-g3-stance-load"
VARIANTS = {"height":BASE,"direction":BASE+"-swing1","earlier_transfer":BASE+"-swing1-lead1.4","pressure_feedback":BASE+"-swing1-pi6"}


def score(row, side, neutral):
    trial,=row["runs"].values()
    folder=MOTION/trial["trial"]
    source=HERE/row["source"]
    xml=folder/"actuated_model.xml"
    assert digest(xml)==row["rig_sha256"] and digest(source/"motion.npz")==row["source_sha256"]
    model=mj.MjModel.from_xml_path(str(xml))
    raw=np.load(source/"motion.npz")["positions_y_up"]
    t,keys=reference(model,raw,json.loads((source/"generation.json").read_text())["fps"])
    keys[:,13]=calibrated_head(model,keys,neutral)
    with np.load(folder/"motion.npz") as f:
        ticks=f["time_s"]
        target=sample(t,keys,ticks)
        actual=f["positions_y_up"][:,SLOTS][...,[0,2,1]]*[1,-1,1]
    delta=actual-target
    free=int(side=="left")
    hip,knee,ankle=(i+free for i in (1,4,7))
    start,end=trial["source_foot"]["spans_s"][0]
    in_lift=(ticks>=start)&(ticks<end)
    # A fixed mid-hold interval avoids choosing a different scoring window for each controller.
    middle=(ticks>=start+(end-start)/3)&(ticks<end-(end-start)/3)
    def rms_cm(vector,mask):
        return 100*np.sqrt(np.mean((vector[mask]**2).sum(axis=1)))
    per_phase={}
    for name,mask in [("requested_lift",in_lift),("middle_third",middle)]:
        per_phase[name]=dict(knee_world_rms_cm=rms_cm(delta[:,knee],mask),
                             ankle_world_rms_cm=rms_cm(delta[:,ankle],mask),
                             thigh_vector_rms_cm=rms_cm(delta[:,knee]-delta[:,hip],mask),
                             shin_vector_rms_cm=rms_cm(delta[:,ankle]-delta[:,knee],mask),
                             frames=int(mask.sum()))
    whole=np.linalg.norm(delta,axis=2)
    np.testing.assert_allclose(100*whole.max(),trial["calibrated_world_max_cm"])
    gate=trial["gate_open_s"]
    return dict(trial=trial["trial"],gate_s=gate,physical_hold_s=trial["upright_hold"]["duration_s"],
                balanced=trial["balance_action_pass"],two_feet_at_end=trial["ended_on_both_feet"],
                whole_body_peak_cm=trial["calibrated_world_max_cm"],peak_s=trial["peak_time_s"],peak_joint=trial["peak_joint"],
                source_crossing_errors_s=trial["qualified_crossing_errors_s"],pose_violation=trial["first_pose_violation"],
                sole_only_steps=trial["sole_only_steps"],steps=trial["steps"],training_eligible=trial["training_eligible"],
                phases=per_phase)


if __name__=="__main__":
    folder=HERE/"omni-trunk-physics"
    neutral=json.loads((HERE/"omni-alignment/neutral-head.json").read_text())["neutral_ray"]
    cases={}
    for label,variant in VARIANTS.items():
        for build in ["mri-small","mri-baseline","mri-large"]:
            suffix="" if build=="mri-baseline" else "-"+build
            rows=json.loads((folder/f"timing-{variant}{suffix}.json").read_text())
            for row in rows:
                side=Path(row["source"]).parent.name.split("-")[0]
                case=cases.setdefault((side,build),dict(stance=side,build=build,source=row["source"],
                                                          rig_sha256=row["rig_sha256"],source_sha256=row["source_sha256"],runs={}))
                assert case["source_sha256"]==row["source_sha256"] and case["rig_sha256"]==row["rig_sha256"]
                case["runs"][label]=score(row,side,neutral)
    assert len(cases)==6 and all(set(c["runs"])==set(VARIANTS) for c in cases.values())
    (folder/"swing-comparison.json").write_text(json.dumps(list(cases.values()),indent=2)+"\n")
