"""Build four-camera captures in two Blender rooms from a written MotionGPT standing prompt."""
import argparse
import hashlib
import json
import os
import secrets
import tempfile
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
MOTION = HERE.parent / "motiongpt"
sys.path.insert(0, str(MOTION))
from cesium_skin import SkinGirth, faces, skin
from fit_foot_skin import FootSkin
from fit_rig_skin import RigSkin
from run_standing_suite import SKILLS, measure
from segment_mass_profile import PROFILES
from pose_admission import first_pose_violation
from world_reference import SLOTS, reference, sample


def export_geometry(trial, folder, rig):
    report = json.loads((trial / "report.json").read_text())
    if hashlib.sha256(rig.read_bytes()).hexdigest() != report["rig_sha256"]:
        raise ValueError("The skin export requires the physical rig used in this trial")
    scale = report.get("body_scale", 1.)
    girth = SkinGirth(arm=report.get("arm_radius_ratio", 1.))
    rig_skin = RigSkin(mujoco.MjModel.from_xml_path(str(rig)), articulated=True)
    with np.load(trial / "motion.npz") as f:
        realized = f["positions_y_up"]
        xyz = realized[..., [0, 2, 1]] * [1, -1, 1]
        vertices = [skin(p, scale, girth=girth, rigid_vertices=rig_skin.pose(q)) for p, q in zip(xyz, f["realized_qpos"], strict=True)]
        times = f["time_s"]
        loads = f["ground_normal_N_left_right_other"]
    np.testing.assert_allclose(np.diff(times), .02, atol=1e-8)
    np.savez_compressed(folder / "geometry.npz", vertices=np.asarray(vertices, np.float32), faces=faces,
                        xyz=xyz, time_s=times)
    return realized, loads


def fixed_mass_draw(folder, profile, requested_seed, vary, previous):
    """Publish one complete run-level seed atomically and reuse it on a retry."""
    path = folder / "mass-draw.json"
    if not path.exists():
        if requested_seed is None and not vary and (previous or {}).get("mass_seed") is None:
            return None, 1.
        seed = requested_seed if requested_seed is not None else (previous or {}).get("mass_seed")
        if seed is None:
            seed = secrets.randbits(63)
        if seed < 0 or profile == "legacy":
            raise ValueError("Mass variation requires a measured profile and a nonnegative seed")
        scale = float(np.random.default_rng(np.random.SeedSequence([seed,1])).uniform(.9,1.1))
        with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as temp:
            json.dump(dict(profile=profile,seed=seed,mass_scale=scale),temp)
        try:
            try:
                os.link(temp.name,path)
            except FileExistsError:
                pass
        finally:
            os.unlink(temp.name)
    draw = json.loads(path.read_text())
    if draw["profile"] != profile or (requested_seed is not None and draw["seed"] != requested_seed):
        raise ValueError("Use a fresh output folder for a different mass distribution")
    return draw["seed"], draw["mass_scale"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--skill", choices=SKILLS, required=True, help="Selects the action measurement only")
    parser.add_argument("--fit-arms", action="store_true", help="Fit wrist and elbow paths and track world-space arm targets")
    parser.add_argument("--mass-profile", choices=(*PROFILES,"legacy"), help="New takes default to the adult MRI reference; archived takes reuse their recorded profile")
    parser.add_argument("--vary-mass", action="store_true", help="Draw and save an independent mass distribution for a new take")
    parser.add_argument("--mass-seed", type=int, help="Choose a different mass draw while replaying the same motion")
    rig_flags = parser.add_mutually_exclusive_group()
    rig_flags.add_argument("--training-orbits", action="store_true", help="Render four moving training cameras at different heights")
    rig_flags.add_argument("--eight", action="store_true", help="Add low dolly, high pan, handheld and wide orbit paths")
    parser.add_argument("--prepare-only", action="store_true", help="Save the physics and skin package for rendering on another machine")
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "generation.json"
    if not meta.exists():
        remote = "studio-" + uuid.uuid4().hex
        command = shlex.join(["../legacy/bin/python", "../generate.py", "../" + remote,
                              "--seed", str(args.seed), "--prompt", args.prompt])
        subprocess.run(["ssh", "llm-60", "cd dancecoach-motion/MotionGPT && HF_HUB_OFFLINE=1 " + command], check=True)
        subprocess.run(["rsync", "-a", f"llm-60:dancecoach-motion/{remote}/", str(folder) + "/"], check=True)
    generation = json.loads(meta.read_text())
    if (generation["prompt"], generation["seed"]) != (args.prompt, args.seed):
        parser.error("Choose a fresh output directory for another prompt or seed")
    check = folder / "motion-check.json"
    previous = json.loads(check.read_text()) if check.exists() else None
    profile = args.mass_profile or (previous.get("mass_profile","legacy") if previous else "adult-mri")
    if previous and (args.vary_mass or args.mass_seed is not None) and previous.get("mass_seed") is None:
        parser.error("Choose a fresh output directory to vary the mass of a previously saved take")
    draw_path = folder/"mass-draw.json"
    if not previous and not args.mass_profile and draw_path.exists():
        profile = json.loads(draw_path.read_text())["profile"]
    seed, scale = fixed_mass_draw(folder,profile,args.mass_seed,args.vary_mass,previous)
    if profile == "legacy":
        extra = ["--world-arm-targets","--stiffer-arms","--fit-arm-path"] if args.fit_arms else []
        trial_name = "standing-controller-50hz-d450" + ("-world-arms2x-fit-path" if args.fit_arms else "") + "-arm-gravity"
    else:
        extra = ["--mass-profile",profile,"--world-arm-targets","--stiffer-arms","--fore-aft-balance",
                 "--arm-velocity","1","--match-arm-lengths","--fit-arm-path","--com-ankles"]
        trial_name = "standing-controller-50hz-d450-world-arms2x-fore-aft-arm-velocity-match-lengths-fit-path-arm-gravity-com-ankles-" + profile
    if seed is not None:
        extra += ["--mass-seed",str(seed),"--mass-scale",str(scale)]
        trial_name += f"-mass{scale:g}-seed{seed}"
    trial = folder / trial_name
    if previous and (previous.get("controller_trial","standing-controller-50hz-d450-arm-gravity") != trial_name
                     or previous["skill"] != args.skill):
        parser.error("Choose a fresh output directory to preserve the previous controller or skill evaluation")
    source = folder / "motion.npz"
    subprocess.run([sys.executable, MOTION / "track_arms.py", "--standing-controller", "--standing-target",
                    source, "--capture-hz", "50", "--lateral-damping", "450", "--arm-gravity", *extra], check=True)
    report = json.loads((trial / "report.json").read_text())
    rig = trial/"actuated_model.xml" if profile != "legacy" else HERE.parents[1]/"data/mujoco_step66/actuated_model.xml"
    for path, key in ((source, "target_sha256"), (rig, "rig_sha256")):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == report[key]
    # This path attempts direct source tracking. A separately qualified planted
    # derivative has its own target, evidence and admission record.
    model = mujoco.MjModel.from_xml_path(str(rig))
    with np.load(trial / "motion.npz") as replay:
        realized = replay["positions_y_up"]
        loads = replay["ground_normal_N_left_right_other"]
        ticks = replay["time_s"]
        violation = first_pose_violation(model, mujoco.MjData(model), replay["realized_qpos"], ticks)
    with np.load(source) as f:
        target = f["positions_y_up"]
    scores = dict(skill=args.skill, controller_trial=trial.name, mass_profile=profile, mass_seed=seed, mass_scale=scale,
                  target_max_right_wrist_above_head_joint_m=float((target[:, 21, 1] - target[:, 15, 1]).max()),
                  source=measure(args.skill, target), realized=measure(args.skill, realized),
                  min_sole_load_N=loads[:, :2].min(0).tolist(), peak_other_load_N=float(loads[:, 2].max()),
                  max_right_wrist_above_head_joint_m=float((realized[:, 21, 1]-realized[:, 15, 1]).max()))
    times, target_world = reference(model, target, generation["fps"])
    actual_world = realized[:, SLOTS][..., [0, 2, 1]] * [1, -1, 1]
    errors = np.linalg.norm(actual_world - sample(times, target_world, ticks), axis=2)
    peak = float(errors.max())
    reasons = []
    if not np.isfinite(errors).all() or peak >= .01:
        reasons.append("world_position_error")
    if violation:
        reasons.append(violation["reason"])
    if not all(scores[k]["action_pass"] and scores[k]["in_place"] for k in ("source", "realized")):
        reasons.append("action_or_stance")
    native_loads = trial/"floor-loads-1ms.npz"
    if native_loads.exists():
        with np.load(native_loads) as data:
            loads = data["loads_N"]
    if not (np.all(loads[:, :2].sum(axis=1)>0) and np.all(loads[:, 2]==0)):
        reasons.append("floor_support")
    scores["admission"] = dict(accepted=not reasons, reasons=reasons, pose_violation=violation,
                               peak_m=peak if np.isfinite(peak) else None, target="size_adjusted_source")
    (folder / "motion-check.json").write_text(json.dumps(scores, indent=2))
    if reasons:
        raise SystemExit("Excluded performance: " + ", ".join(reasons))
    export_geometry(trial, folder, rig)
    with (folder/"geometry.npz").open("rb") as geometry:
        scores["admission"]["geometry_sha256"] = hashlib.file_digest(geometry, "sha256").hexdigest()
    (folder/"motion-check.json").write_text(json.dumps(scores, indent=2))
    if args.prepare_only:
        return
    rig_flag = "--training-orbits" if args.training_orbits else "--eight" if args.eight else "--four"
    for room in ("studio", "rehearsal"):
        subprocess.run(["blender", "-b", "-t", "8", "--python-exit-code", "1", "-P",
                        HERE / "render_prompt_studio.py", "--", rig_flag, folder, room], check=True)

    subprocess.run(["blender", "-b", "--python-exit-code", "1", "-P", HERE / "check_prompt_studio.py",
                    "--", rig_flag, folder], check=True)
    for room in ("studio", "rehearsal"):
        inputs = []
        cameras = ["Fixed", "Moving", "Side", "RearDiagonal"]
        if args.training_orbits:
            cameras = [f"TrainingOrbit{i+1}" for i in range(4)]
        elif args.eight:
            cameras.extend(["LowDolly", "HighPan", "Handheld", "WideOrbit"])
        for camera in cameras:
            inputs.extend(["-framerate", "50", "-i", str(folder / room / "50hz" / camera / "%04d.png")])
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex",
                        f"xstack=inputs={len(cameras)}:grid={len(cameras)//2}x2", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        folder / room / ("eight-cameras.mp4" if args.eight else "four-cameras.mp4")], check=True)


if __name__ == "__main__":
    main()
