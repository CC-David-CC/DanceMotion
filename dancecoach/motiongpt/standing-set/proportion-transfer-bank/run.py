"""Generate the registered motions on llm-60 and compare two fixed controllers on qualifying sources."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

bank = Path(__file__).resolve().parent
sys.path.insert(0, str(bank.parent))
from test_basic_proportion_transfer import measure, trial

protocol = json.loads((bank / "protocol.json").read_text())
for name, expected in protocol["file_hashes"].items():
    assert hashlib.sha256((bank.parent / name).read_bytes()).hexdigest() == expected
seen = set(protocol["prior_trajectory_hashes"])
rows = []
pending = []
with ThreadPoolExecutor(3) as pool:
    for task in protocol["tasks"]:
        folder = bank / f"{task['skill']}-{task['seed']}"
        folder.mkdir(exist_ok=True)
        remote = "proportion-transfer-" + folder.name
        command = shlex.join(["../legacy/bin/python", "../generate.py", "../" + remote,
                              "--seed", str(task["seed"]), "--prompt", task["prompt"]])
        with (folder / "generation.log").open("a") as log:
            subprocess.run(["ssh", "llm-60", f"cd dancecoach-motion/MotionGPT && if [ ! -s ../{remote}/generation.json ]; then HF_HUB_OFFLINE=1 {command}; fi"],
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        for name in ("generation.json", "motion.npz"):
            subprocess.run(["scp", f"llm-60:dancecoach-motion/{remote}/{name}", folder], check=True)
        metadata = json.loads((folder / "generation.json").read_text())
        assert all(metadata[k] == task[k] for k in ("seed", "prompt"))
        source = folder / "motion.npz"
        with np.load(source) as arrays:
            pose = np.ascontiguousarray(arrays["positions_y_up"], dtype="<f8")
        assert pose.shape == (metadata["frames"], 22, 3) and np.isfinite(pose).all()
        header = json.dumps([metadata["fps"], list(pose.shape)], separators=(",", ":"))
        digest = hashlib.sha256(header.encode() + b"\n" + pose.tobytes()).hexdigest()
        scores = measure(task["skill"], pose)
        row = dict(**task, clip=str(folder.relative_to(bank.parent)), source=scores,
                   source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   trajectory_sha256=digest, distinct=digest not in seen, trials=[])
        rows.append(row)
        seen.add(digest)
        if row["distinct"] and scores["in_place"] and scores["action_pass"]:
            pending += [(row, pool.submit(trial, (row, corrected))) for corrected in (False, True)]
        print(task["skill"], row["distinct"], scores, flush=True)
    for row, future in pending:
        row["trials"].append(future.result())
(bank / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")
