"""Repeat the two balanced trials with the calibrated neck command."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json

import replay_proposals as trials
from screen import HERE, BALANCE

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--chest", type=float, default=0.)
parser.add_argument("--source-time",action="store_true")
parser.add_argument("--gain",type=float)
parser.add_argument("--pressure",action="store_true")
parser.add_argument("--stance-load",action="store_true")
parser.add_argument("--trunk-bank",action="store_true",help="Replay support-screened proposals from the trunk-guided generator.")
parser.add_argument("--builds",nargs="+",choices=["mri-baseline","mri-small","mri-large"],default=["mri-baseline"])
parser.add_argument("--swing-path",type=float,default=0.)
parser.add_argument("--support-lead",type=float,default=.65)
parser.add_argument("--pressure-integral",type=float,default=0.)
parser.add_argument("--pelvis-y",action="store_true")
args = parser.parse_args()
report = json.loads((HERE/"omni-head-screen.json").read_text())
calibration = {k:report[k] for k in ("calibration","calibration_sha256","neutral_ray","calibration_frames")}
path = HERE/"omni-alignment/neutral-head.json"
if path.exists():
    if json.loads(path.read_text()) != calibration:
        raise ValueError("Archived calibration differs from the selected neutral clip")
else:
    path.write_text(json.dumps(calibration,indent=2)+"\n")
trials.OUTPUT = BALANCE/"omni-neck-261139"
trials.OPTIONS += ["--planned-stance","--landing-com-ankles","--finish-transfer","--head-calibration",str(path)]
if args.chest:
    trials.OUTPUT = BALANCE/f"omni-neck-261139-chest{args.chest:g}"
    trials.OPTIONS += ["--chest-tracking",str(args.chest)]
if args.source_time:
    trials.OUTPUT = trials.OUTPUT.with_name(trials.OUTPUT.name+"-source-time")
    trials.OPTIONS.append("--source-timed-lift")
if args.gain is not None:
    trials.OUTPUT = trials.OUTPUT.with_name(trials.OUTPUT.name+f"-g{args.gain:g}")
    trials.OPTIONS += ["--transfer-gain",str(args.gain)]
if args.pressure:
    trials.OUTPUT = trials.OUTPUT.with_name(trials.OUTPUT.name+"-cop")
    trials.OPTIONS.append("--pressure-transfer")
if args.stance_load:
    trials.OUTPUT = trials.OUTPUT.with_name(trials.OUTPUT.name+"-stance-load")
    trials.OPTIONS.append("--stance-load-gate")
if args.swing_path:
    trials.OUTPUT=trials.OUTPUT.with_name(trials.OUTPUT.name+f"-swing{args.swing_path:g}")
    trials.OPTIONS+=["--swing-path",str(args.swing_path)]
if args.support_lead!=.65:
    trials.OUTPUT=trials.OUTPUT.with_name(trials.OUTPUT.name+f"-lead{args.support_lead:g}")
    trials.OPTIONS+=["--support-lead",str(args.support_lead)]
if args.pressure_integral:
    trials.OUTPUT=trials.OUTPUT.with_name(trials.OUTPUT.name+f"-pi{args.pressure_integral:g}")
    trials.OPTIONS+=["--sole-pressure-integral",str(args.pressure_integral)]
if args.pelvis_y:
    trials.OUTPUT=trials.OUTPUT.with_name(trials.OUTPUT.name+"-pelvis-y")
    trials.OPTIONS.append("--pelvis-fore-aft")
baseline = json.loads((HERE/"omni-balance-qualification.json").read_text())["trials"]
jobs = [(HERE.parents[2]/r["source"],r["stance"],"calibrated-neck",r["build"])
        for r in baseline if r["balance_action_pass"]]
if args.trunk_bank:
    checked=json.loads((HERE/"omni-trunk-physics/verification.json").read_text())
    jobs=[]
    for row in checked:
        mid=row["support_checks"][1]
        if mid["positive_normal_ticks"]==mid["source_ticks"] and mid["pressure_outside_stance_foot_ticks"]==0:
            source=HERE/row["source"]
            jobs.append((source,source.parent.name.split("-")[0],"trunk-guided","mri-baseline"))
    trials.OUTPUT=trials.OUTPUT.with_name(trials.OUTPUT.name+"-trunk")
jobs=[(src,side,kind,build) for src,side,kind,_ in jobs for build in args.builds]
if not jobs:
    parser.exit(message="No support-qualified sources for this configuration.\n")
with ThreadPoolExecutor(min(4,len(jobs))) as pool:
    for job,row in zip(jobs,pool.map(trials.run,jobs),strict=True):
        dest = trials.OUTPUT/(job[0].name+"-"+job[3])
        (dest/"admission.json").write_text(json.dumps(row,indent=2)+"\n")
