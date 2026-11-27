"""Run only source-qualified T2M-GPT targets through the existing free-root controller."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import replay_proposals as trials
from screen import HERE, BALANCE

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("seeds",nargs="*",type=int)
parser.add_argument("--builds",nargs="+",default=["mri-baseline"])
parser.add_argument("--planned",action="store_true")
parser.add_argument("--settle",action="store_true")
parser.add_argument("--two-second",action="store_true")
args=parser.parse_args()
bank=HERE/("t2m-timed" if args.two_second else "t2m-guided-standing")
choices=json.loads((bank/"screen.json").read_text())["candidates"]
trials.OUTPUT=BALANCE/("t2m-planned-261135" if args.planned else "t2m-transfer-261135")
if args.planned:
    trials.OPTIONS += ["--planned-stance","--landing-com-ankles"]
if args.settle:
    if not args.planned:
        parser.error("--settle requires --planned")
    trials.OPTIONS.append("--finish-transfer")
    trials.OUTPUT=BALANCE/"t2m-settled-261135"
if args.two_second:
    trials.OUTPUT=trials.OUTPUT.with_name(trials.OUTPUT.name+"-timed")
jobs=[]
for relative in choices:
    source=HERE/relative
    if not args.seeds or int(source.name) in args.seeds:
        for build in args.builds:
            jobs.append((source,source.parent.name.split('-')[0],"constrained-decoder",build))
def check(job):
    source,side,_,build=job
    dest=trials.OUTPUT/(source.name+'-'+build)
    evidence=dest/'admission.json'
    if evidence.is_file():
        return json.loads(evidence.read_text())
    row=trials.run(job)
    evidence.write_text(json.dumps(row,indent=2)+'\n')
    s=row['physics']['stance'][side]
    print(source.name,build,s['qualified_hold']['duration_s'],s['physics_pass'],flush=True)
    return row
with ThreadPoolExecutor(3) as pool:
    list(pool.map(check,jobs))
