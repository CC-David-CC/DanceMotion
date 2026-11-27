"""Exercise the Kimodo standing-controller settings on five prompted MotionGPT motions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from body_size import baseline_equivalent_pose
from run_standing_suite import measure
from score_proportioned_basics import sources

HERE = Path(__file__).resolve().parent
BUILDS = {
    "baseline": (1., 1., 1., 1., 1.),
    "small": (.85, 1.12, 1.08, 1., .95),
    "large": (1.15, .9, 1., .92, 1.05),
}


def run(case):
    skill, folder, build, mode, seed, mass_scale = case
    balance = mode == "balance"
    damping = "675" if balance else "450"
    source = folder / "motion.npz"
    scale, arm, thigh, shin, torso = BUILDS[build]
    flags = ["--standing-controller", "--capture-hz", "50", "--world-arm-targets",
             "--stiffer-arms", "--arm-velocity", "1", "--match-arm-lengths", "--fit-arm-path",
             "--arm-gravity", "--lateral-damping", damping, "--standing-target", str(source)]
    if balance:
        flags += ["--reach-aware-ankles", "--reach-aware-lean", "--quadratic-lean-taper"]
    if mode in ("adult-mri","gymnast"):
        flags += ["--mass-profile",mode,"--fore-aft-balance","--com-ankles"]
    if seed is not None:
        flags += ["--mass-seed",str(seed),"--mass-scale",str(mass_scale)]
    if mode == "mass":
        flags += ["--trial-rig", str(HERE/"standing-set/body-reference/adult-segment-masses.xml"), "--fore-aft-balance", "--com-ankles"]
    if mode == "combined":
        flags += ["--pelvis-upright", "--stance-feedforward", "--fore-aft-balance", "--com-ankles"]
    if mode == "upright":
        flags += ["--pelvis-upright", "--fore-aft-balance", "--com-ankles"]
    if mode == "feedforward":
        flags += ["--stance-feedforward", "--fore-aft-balance", "--com-ankles"]
    if mode == "inverse":
        flags += ["--standing-inverse-dynamics"]
    if mode == "chest":
        flags.remove("--world-arm-targets")
        flags[flags.index("--arm-velocity")+1] = "0.125"
        flags += ["--torso-compensation","0.5","--pitch-only-compensation","--fore-aft-balance","--com-ankles"]
    if mode == "moment":
        flags += ["--ankle-moment"]
    if mode == "com":
        flags += ["--fore-aft-balance", "--com-ankles"]
    if build != "baseline":
        flags += ["--size-aware-gains", "--body-scale", str(scale), "--arm-ratio", str(arm),
                  "--thigh-ratio", str(thigh), "--shin-ratio", str(shin), "--torso-ratio", str(torso)]
    command = [sys.executable, HERE / "track_arms.py", *flags]
    finished = subprocess.run([*command, "--print-report-path"], capture_output=True, text=True)
    if finished.returncode:
        raise RuntimeError(finished.stderr + finished.stdout)
    report_path = Path(finished.stdout.strip().splitlines()[-1])
    trial = report_path.parent
    report = json.loads(report_path.read_text())
    assert report["target_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    with np.load(source) as data:
        target = measure(skill,data["positions_y_up"])
    with np.load(trial / "motion.npz") as data:
        normalized = baseline_equivalent_pose(data["positions_y_up"],scale,arm)
        observed = measure(skill,normalized)
        np.testing.assert_allclose(np.diff(data["time_s"]),.02)
        loads = data["ground_normal_N_left_right_other"]
        sole_only = (loads[:,:2].sum(1)>0) & (loads[:,2]==0)
    audit = report.get("integrated_floor_support")
    native_pass = audit is None or audit["sole_only_steps"] == audit["steps"]
    return dict(skill=skill, native_support=audit, mass_profile=report.get("segment_masses"), build=build, trial=str(trial.relative_to(HERE)), source_sha256=report["target_sha256"],
                source=target, realized=observed, supported_samples=int(sole_only.sum()), samples=len(loads),
                wrist=report["reach"], passed=bool(native_pass and sole_only.all() and all(
                    m["action_pass"] and m["in_place"] for m in (target,observed))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for name in ("balance", "com", "moment", "chest", "inverse", "feedforward", "upright", "combined", "mass", "adult-mri", "gymnast"):
        modes.add_argument("--"+name, action="store_const", const=name, dest="mode")
    parser.add_argument("--mass-seed", type=int)
    parser.add_argument("--mass-scale", type=float, default=1.)
    parser.add_argument("--transfer-seed", type=int, help="Use independent mass draws on distinct transfer motions")
    args = parser.parse_args()
    mode = args.mode or "baseline"
    if (args.mass_seed is not None or args.mass_scale != 1.) and (mode not in ("adult-mri","gymnast") or args.mass_seed is None):
        parser.error("Varied-mass sweeps require a named profile and a mass seed")
    jobs = [(s,p,b,mode,args.mass_seed,args.mass_scale) for s,p in sources.items() for b in BUILDS]
    name = "normalized-basic-suite.json" if mode == "baseline" else f"normalized-basic-suite-{mode}.json"
    if args.transfer_seed is not None:
        if mode not in ("adult-mri","gymnast") or args.mass_seed is not None or args.mass_scale != 1:
            parser.error("Transfer draws require a named profile and their own sweep seed")
        paths = {"stand":"frozen-bank-01/stand-261125710","raise-left":"candidates/raise-left-261125461",
                 "raise-right":"frozen-bank-01/raise-right-261125712","right-wave":"frozen-bank-01/right-wave-261125714"}
        rng = np.random.default_rng(args.transfer_seed)
        jobs = []
        for skill, rel in paths.items():
            folder = HERE/"standing-set"/rel
            with np.load(folder/"motion.npz") as a, np.load(sources[skill]/"motion.npz") as b:
                assert not np.array_equal(a["positions_y_up"],b["positions_y_up"])
            for build in BUILDS:
                jobs.append((skill,folder,build,mode,int(rng.integers(2**32)),float(rng.uniform(.9,1.1))))
        name = f"normalized-transfer-{mode}-{args.transfer_seed}.json"
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(run,jobs))
    if args.mass_seed is not None:
        name = name[:-5] + f"-mass{args.mass_scale:g}-seed{args.mass_seed}.json"
    (HERE/"standing-set"/name).write_text(json.dumps(rows,indent=2)+"\n")
