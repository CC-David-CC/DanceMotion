"""Generate a standing skill, apply the physics veto and capture an admitted take."""
import argparse
import json
import shlex
import subprocess
import sys
import uuid
from pathlib import Path

from capture_planted import prepare, render_and_pack
from prompt_studio import MOTION, SKILLS, measure, np
from verify_planted_trials import verify


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--prompt",required=True)
    p.add_argument("--skill",required=True,choices=SKILLS)
    p.add_argument("--rig-trial",required=True,type=Path)
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--attempts",default=3,type=int)
    p.add_argument("--prepare-only",action="store_true")
    args=p.parse_args()
    if args.attempts<1: p.error("attempts must be positive")
    rig=args.rig_trial.resolve()
    if not (rig/"actuated_model.xml").is_file(): p.error("missing actuated rig")
    root=args.output.resolve()
    root.mkdir(exist_ok=False,parents=True)
    prompt=args.prompt
    for n in range(args.attempts):
        seed=args.seed+n
        attempt=root/f"attempt-{n+1}"
        attempt.mkdir()
        source=attempt/"source"
        remote="planted-"+uuid.uuid4().hex
        argv=["../legacy/bin/python","../generate.py","../"+remote,"--seed",str(seed),"--prompt",prompt]
        subprocess.run(["ssh","llm-60","cd dancecoach-motion/MotionGPT && HF_HUB_OFFLINE=1 "+shlex.join(argv)],check=True)
        subprocess.run(["rsync","-a","llm-60:dancecoach-motion/"+remote+"/",str(source)+"/"],check=True)
        with np.load(source/"motion.npz") as f:
            action=measure(args.skill,f["positions_y_up"])
        verdict=dict(request=args.prompt,prompt=prompt,seed=seed,source_action=action,accepted=False)
        if action["action_pass"] and action["in_place"]:
            trial=attempt/args.skill/"rig"
            cmd=[sys.executable,MOTION/"whole_pose_trial.py",rig,source,trial,"--planted","--cartesian","--arm-phrase"]
            if args.skill=="stand": cmd.append("--hold")
            if args.skill in ("open-arms","right-wave"): cmd.extend(["--speed","0.4"])
            subprocess.run(cmd,check=True)
            physics=verify(trial/"report.json")
            verdict.update(physics=physics,accepted=physics["passed"])
            if physics["pose_violations"]:
                issue=next(iter(physics["pose_violations"].values()))
                feedback=(f"Keep {issue['joint'].removeprefix('joint_')} comfortably inside its range."
                          if "joint" in issue else "Keep the limbs clear of the torso and floor.")
            else:
                feedback="Move smoothly and keep both feet planted throughout."
        else:
            feedback=("Hold a quiet standing pose with straight legs and both feet on the floor."
                      if args.skill=="stand" else
                      "Stay upright in place. Perform the requested arm movement exactly as described.")
        (attempt/"verdict.json").write_text(json.dumps(verdict,indent=2)+"\n")
        if verdict["accepted"]:
            out=root/"capture"
            prepare(trial,out)
            if not args.prepare_only: render_and_pack(out)
            return
        prompt=args.prompt+" "+feedback
    raise SystemExit(f"All {args.attempts} proposals rejected; see {root}")


if __name__=="__main__":
    main()
