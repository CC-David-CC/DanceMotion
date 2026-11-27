"""Replay both published 700-damping builds and compare every retained pose before scoring step loads."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[1]
sys.path.insert(0,str(root))
from body_size import baseline_equivalent_pose
from run_standing_suite import wave_crossings,measure
source=here.parent/"motion.npz"
qual=json.loads((root.parent/"site/6/proportioned-wave.json").read_text())
rows=[]
for trial in qual["trials"]:
    if trial["damping"]!=700:continue
    folder=here.parent/trial["trial"]
    cfg=json.loads((folder/"report.json").read_text())
    out=here/(trial["trial"]+".npz")
    args=["--standing-target",source,"--standing-controller","--capture-hz","50","--arm-gravity",
          "--reach-aware-ankles","--size-aware-gains","--lateral-damping","700","--audit-floor-loads",out]
    for param in ("body_scale","arm_ratio","thigh_ratio","torso_ratio"):
        args.extend(["--"+param.replace("_","-"),str(cfg[param])])
    subprocess.run([sys.executable,root/"track_arms.py",*args],check=True)
    with np.load(out) as audit,np.load(folder/"motion.npz") as original:
        assert audit["target_sha256"]==qual["source_sha256"]
        np.testing.assert_array_equal(audit["sample_time_s"],original["time_s"])
        np.testing.assert_array_equal(audit["positions_y_up"],original["positions_y_up"])
        loads=audit["floor_normal_N"]
        assert loads.shape==(cfg["steps"],3) and np.isfinite(loads).all()
        support=loads[:,:2].sum(axis=1)
        missing=np.flatnonzero(support<=0)
        pose=baseline_equivalent_pose(audit["positions_y_up"],cfg["body_scale"],cfg["arm_ratio"])
        lateral=pose[0,2]-pose[0,1]
        lateral[1]=0
        lateral/=np.linalg.norm(lateral)
        excursions={}
        for i,side in enumerate(("left","right")):
            runs=wave_crossings((pose[:,20+i]-pose[:,16+i])@lateral,pose[:,20+i,1]>pose[:,18+i,1])
            excursions[side]=[audit["sample_time_s"][indices].tolist() for _,indices in runs if indices]
        assert excursions["right"]==[trial["half_excursion_simulation_times_s"]]
        screen=measure("right-wave",pose)
        slip={}
        for side,label in enumerate(("left","right")):
            mask=loads[:,side]>0
            speed=audit["sole_tangential_speed_m_s"][mask,side]
            assert np.isfinite(speed).all() and (speed>=0).all()
            slip[label]=dict(loaded_steps=int(mask.sum()),mean_mm_s=float(speed.mean()*1000),
                             p95_mm_s=float(np.percentile(speed,95)*1000),max_mm_s=float(speed.max()*1000),
                             integrated_contact_motion_mm=float(speed.sum()*cfg["timestep_s"]*1000),
                             max_contact_penetration_mm=float(audit["deepest_loaded_contact_m"][:,side].max()*1000))
        rows.append(dict(sole_slip=slip,build=trial["build"],steps=len(loads),dt_s=float(audit["timestep_s"]),
                         unsupported_step_indices=missing.tolist(),nonsole_loaded_steps=int(np.sum(loads[:,2]>0)),
                         min_sole_load_N=float(support.min()),under_1N_steps=int(np.sum(support<1)),
                         matched_pose_frames=len(original["time_s"]),half_excursions_s=excursions,in_place=screen["in_place"],normalized_pelvis_span_m=screen["range_m"]))
(here/"results.json").write_text(json.dumps(dict(seed=qual["seed"],target_sha256=qual["source_sha256"],builds=rows),indent=2))
for r in rows:print(r["build"],r["min_sole_load_N"],len(r["unsupported_step_indices"]),r["nonsole_loaded_steps"])
