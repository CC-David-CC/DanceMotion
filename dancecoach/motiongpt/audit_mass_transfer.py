"""Verify the compiled mechanics and continuous support for the fixed-mass sweeps."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from segment_mass_profile import GROUPS

HERE = Path(__file__).resolve().parent
SUITE = HERE / "standing-set"


def wrist_errors_cm(trial, report):
    with np.load(trial.parent/"motion.npz") as f:
        source = f["positions_y_up"]
    times = np.arange(len(source))/report["source_hz"]
    with np.load(trial/"motion.npz") as f:
        valid = f["time_s"] <= times[-1]
        ticks,actual = f["time_s"][valid], f["positions_y_up"][valid]
    lateral = source[0,2]-source[0,1]
    lateral[1]=0
    lateral/=np.linalg.norm(lateral)
    up=np.array([0.,1.,0.])
    basis=np.stack([lateral,up,np.cross(lateral,up)])
    target=np.zeros_like(actual[:,20:22])
    for a,b in ((16,18),(18,20)):
        segments=(source[:,b:b+2]-source[:,a:a+2])@basis.T
        direction=np.column_stack([np.interp(ticks,times,c) for c in segments.reshape(len(times),6).T]).reshape(-1,2,3)
        length=np.linalg.norm(actual[:,b:b+2]-actual[:,a:a+2],axis=-1).mean(0)
        target+=direction/np.linalg.norm(direction,axis=-1,keepdims=True)*length[None,:,None]
    error=100*np.linalg.norm(actual[:,20:22]-actual[:,16:18]-target,axis=-1)
    np.testing.assert_allclose(error.mean(0),100*np.asarray(report["reach"]["mean_wrist_error_m"]),atol=1e-6)
    return error


def audit():
    cases = {}
    reference = {}
    same_motion = {}
    for run in ("adult-mri","gymnast","adult-mri-mass0.9-seed26112611","adult-mri-mass1.1-seed26112612"):
        rows = json.loads((SUITE/f"normalized-basic-suite-{run}.json").read_text())
        assert len({(r["build"],r["skill"]) for r in rows}) == len(rows) == 15
        trials = []
        for row in rows:
            path = HERE/row["trial"]
            rig = path/"actuated_model.xml"
            report = json.loads((path/"report.json").read_text())
            masses = report["segment_masses"]
            assert report["rig_sha256"] == hashlib.sha256(rig.read_bytes()).hexdigest()
            assert same_motion.setdefault(row["skill"],row["source_sha256"]) == row["source_sha256"]
            m = mujoco.MjModel.from_xml_path(str(rig))
            groups = {g:float(sum(m.body("body_"+p).mass.item() for p in parts)) for g,parts in GROUPS.items()}
            for g,mass in groups.items():
                np.testing.assert_allclose(mass,masses["group_mass_kg"][g],atol=1e-8,rtol=0)
            total = sum(groups.values())
            key = row["build"]
            if key not in reference:
                assert run == "adult-mri"
                reference[key] = (m,groups,total)
            baseline,base_groups,base_total = reference[key]
            for attr in ("body_pos","geom_size","geom_pos","geom_friction","actuator_forcerange","actuator_biasprm","jnt_range"):
                np.testing.assert_array_equal(getattr(m,attr),getattr(baseline,attr))
            np.testing.assert_allclose(total,base_total*masses.get("mass_scale",1.),atol=1e-8)
            if run.startswith("adult-mri"):
                share_changes = [mass/total/(base_groups[g]/base_total)-1 for g,mass in groups.items()]
                assert max(map(abs,share_changes))<=masses.get("max_relative_share_change",0.)+1e-9
            with np.load(path/"floor-loads-1ms.npz") as audit:
                loads = audit["loads_N"]
                assert loads.shape == (report["steps"],3) and np.isfinite(loads).all()
                dt = float(audit["timestep_s"])
                np.testing.assert_allclose(dt,.001)
                sole = (loads[:,:2].sum(1)>0) & (loads[:,2]==0)
            error = wrist_errors_cm(path, report)
            trials.append(dict(skill=row["skill"],build=key,trial=str(path.relative_to(HERE)),total_kg=total,
                right_arm_kg=sum(groups["right_"+s] for s in ("upper_arm","forearm","hand")),
                action=row["realized"]["action_pass"],in_place=row["realized"]["in_place"],
                steps=len(loads),sole_only_steps=int(sole.sum()),max_nonsole_load_N=float(loads[:,2].max()),
                worst_side_mean_wrist_cm=float(error.mean(0).max()),
                worst_side_p95_wrist_cm=float(np.percentile(error,95,axis=0).max()),max_wrist_error_cm=float(error.max()),
                passed=bool(row["passed"] and sole.all())))
        cases[run]=trials
    output=SUITE/"mass-transfer-audit.json"
    output.write_text(json.dumps(cases,indent=2)+"\n")
    for run,records in cases.items():
        print(run,sum(r["passed"] for r in records),"/",len(records),"worst mean wrist cm",
              round(max(r["worst_side_mean_wrist_cm"] for r in records),2))
        for r in records:
            if not r["passed"]:
                print(r["skill"],r["build"],r["action"],r["in_place"],r["steps"]-r["sole_only_steps"],r["max_nonsole_load_N"])


if __name__=="__main__":
    audit()
