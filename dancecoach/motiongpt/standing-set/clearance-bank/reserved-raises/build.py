"""Reserve a new prompt bank for camera evaluation and retain every attempt."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from raise_labels import measure

motion = here.parents[2]
templates = [
    "Generate motion: a person standing still lifts their {side} arm overhead as if answering a question and lowers it.",
    "Generate motion: the person slowly reaches up high with their {side} hand, holding the other arm at their side.",
]
jobs = [dict(seed=2611253101+i, side=side, prompt=templates[i//2].format(side=side))
        for i, side in enumerate(["left", "right", "left", "right"])]
parser = argparse.ArgumentParser()
parser.add_argument("--training-expansion", action="store_true")
args = parser.parse_args()
prefix = "reserved"
if args.training_expansion:
    here = here.with_name("raise-training-expansion")
    here.mkdir(exist_ok=True)
    prefix = "raise-training"
    templates = [
        "Generate motion: standing in place, the person reaches their {side} hand straight up toward the ceiling and brings it down.",
        "Generate motion: a person raises the {side} arm high to answer a question, pauses overhead, then lowers the arm.",
        "Generate motion: the person stands upright and slowly lifts the {side} arm above their head while the other arm hangs down.",
    ]
    jobs = [dict(seed=2611254101+i, side=side, prompt=templates[i//2].format(side=side))
            for i, side in enumerate(["left", "right"] * len(templates))]
(here / "protocol.json").write_text(json.dumps(jobs, indent=2))

def digest(path):
    with np.load(path) as f:
        return hashlib.sha256(f["positions_y_up"].tobytes()).hexdigest()

seen = {}
for record in sorted(motion.rglob("generation.json")):
    path = record.with_name("motion.npz")
    if here not in path.parents and path.exists():
        seen[digest(path)] = str(path.relative_to(motion))
rows = []
for job in jobs:
    name = f"{prefix}-{job['seed']}"
    folder = here / name
    folder.mkdir(exist_ok=True)
    if not (folder / "generation.json").exists():
        cmd = shlex.join(["../legacy/bin/python", "../generate.py", "../"+name,
                          "--seed", str(job["seed"]), "--prompt", job["prompt"]])
        subprocess.run(["ssh", "llm-60", f"cd dancecoach-motion/MotionGPT && if [ ! -s ../{name}/generation.json ]; then HF_HUB_OFFLINE=1 {cmd}; fi"], check=True)
        for file in ["motion.npz", "generation.json"]:
            subprocess.run(["scp", f"llm-60:dancecoach-motion/{name}/{file}", folder], check=True)
    record = json.loads((folder/"generation.json").read_text())
    assert record["seed"] == job["seed"] and record["prompt"] == job["prompt"]
    src = folder / "motion.npz"
    key = digest(src)
    duplicate = seen.get(key)
    seen.setdefault(key, str(src.relative_to(motion)))
    with np.load(src) as f:
        target = measure(f["positions_y_up"], record["fps"])
    sim = folder / "standing-controller-50hz-d450-world-arms2x/motion.npz"
    if not sim.with_name("report.json").exists():
        with (folder/"simulation.log").open("w") as log:
            subprocess.run([sys.executable, motion/"track_arms.py", "--standing-skill", "raise-"+job["side"],
                            "--standing-controller", "--standing-target", src, "--capture-hz", "50",
                            "--lateral-damping", "450", "--world-arm-targets", "--stiffer-arms"], stdout=log, check=True)
    with np.load(sim) as f:
        assert np.allclose(np.diff(f["time_s"]), .02)
        observed = measure(f["positions_y_up"], 50)
        supported = bool((f["ground_normal_N_left_right_other"][:, :2].sum(axis=1)>0).all())
    qualified = duplicate is None and supported and target["sides"] == observed["sides"] == [job["side"]]
    rows.append(dict(**job, sha256=key, duplicate_of=duplicate, target=target, realized=observed,
                     supported=supported, qualified=qualified))
    (here/"results.json").write_text(json.dumps(rows, indent=2))
    print(name, job["side"], observed["sides"], qualified, flush=True)
