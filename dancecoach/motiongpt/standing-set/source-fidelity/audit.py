"""Separate world-space motion edits, IK residual, motor error and reconstructed RGB error."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[3]
capture=root/"dancecoach/dataset/coverage-v1"
design=json.loads((capture/"shards.json").read_text())
result=[]
for row in design:
    if row["split"]=="test":continue
    folder=capture/"shards"/row["shard"]
    def describe(folder, report):
        with np.load(folder/"trajectory.npz") as f:
            src,plan,cmd,sim=(f[k] for k in ("generated","expected","command","actual"))
            time=f["time_s"]
            loads=f["load_N"]
            names=f["landmarks"].tolist()
            norm=lambda delta:100*np.linalg.norm(delta,axis=-1)
            error=norm(sim-src)
            tick,joint=np.unravel_index(np.argmax(error),error.shape)
            moving=norm((sim-sim[0])-(src-src[0]))
            wrists=[names.index("left_wrist"),names.index("right_wrist")]
            shoulders=[names.index("left_shoulder"),names.index("right_shoulder")]
            arm=norm((sim[:,wrists]-sim[:,shoulders])-(src[:,wrists]-src[:,shoulders]))
            feet=[names.index(n) for n in ("left_ankle","right_ankle","left_toe","right_toe")]
            # A fixed point within radius r of all samples requires every pair to lie at most 2r apart.
            stationary_lower_bound=max(float(norm(src[:,None,j]-src[None,:,j]).max()/2) for j in feet)
            return dict(fixed_feet_minimum_possible_peak_cm=stationary_lower_bound,speed=report["playback_speed"],generated_to_sim_peak_cm=float(error.max()),
                worst_joint=names[joint],worst_time_s=float(time[tick]),final_max_cm=float(error[-1].max()),
                edit_peak_cm=float(norm(plan-src).max()),ik_peak_cm=float(norm(cmd-plan).max()),
                motor_peak_cm=float(norm(sim-cmd).max()),plan_to_sim_peak_cm=float(norm(sim-plan).max()),
                movement_from_start_peak_error_cm=float(moving.max()),wrist_world_peak_cm=float(error[:,wrists].max()),
                wrist_relative_to_shoulder_peak_cm=float(arm.max()),sole_only_fraction=report["sole_only_steps"]/report["steps"],
                both_soles_loaded_fraction=float(np.mean((loads[:,0]>0)&(loads[:,1]>0))))
    report=json.loads((folder/"controller-report.json").read_text())
    result.append(dict(skill=row["skill"],group=row["group"],split=row["split"],build=row["build"],variant="released",
                       **describe(folder,report)))
    if row["skill"]=="right-wave" and row["split"]=="train":
        for variant in ("generated-body","original-tempo","source-foot-placement","motion-contacts","generated-body-original-tempo"):
            trial=here/variant/row["build"]
            if (trial/"report.json").is_file():
                result.append(dict(skill=row["skill"],group=row["group"],split=row["split"],build=row["build"],variant=variant,
                    **describe(trial,json.loads((trial/"report.json").read_text()))))
(here/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
for variant in sorted({r["variant"] for r in result}):
    rows=[r for r in result if r["variant"]==variant]
    print(variant,len(rows))
    for k in ("generated_to_sim_peak_cm","movement_from_start_peak_error_cm","plan_to_sim_peak_cm","motor_peak_cm","wrist_relative_to_shoulder_peak_cm","sole_only_fraction"):
        print(k,np.round([min(r[k] for r in rows),max(r[k] for r in rows)],3))
