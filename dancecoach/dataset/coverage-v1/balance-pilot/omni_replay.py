"""Replay source-qualified OmniControl clips using the existing controller and adult mass profile."""
from concurrent.futures import ThreadPoolExecutor
import json

import replay_proposals as trials
from screen import HERE, BALANCE

trials.OUTPUT = BALANCE/"omni-settled-261139"
trials.OPTIONS += ["--planned-stance", "--landing-com-ankles", "--finish-transfer"]
jobs = []
for bank in ["omni-balance", "omni-excerpts"]:
    screened = json.loads((HERE/bank/"screen.json").read_text())
    for relative in screened["candidates"]:
        source = HERE/relative
        jobs.append((source, source.parent.name.split("-")[0], bank, "mri-baseline"))
if len({(j[0].name,j[3]) for j in jobs}) != len(jobs):
    raise ValueError("Trial directories would collide")

def check(job):
    row = trials.run(job)
    folder = trials.OUTPUT/(job[0].name+"-"+job[3])
    (folder/"admission.json").write_text(json.dumps(row, indent=2)+"\n")
    return row["physics"]["stance"][row["stance"]]

with ThreadPoolExecutor(3) as pool:
    for result in pool.map(check, jobs):
        print(result["qualified_hold"], result["physics_pass"], flush=True)
