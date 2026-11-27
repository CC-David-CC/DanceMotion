"""Run the shared planted upper-body controller against a saved rig suite."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from verify_planted_trials import verify

ROOT = Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--plan-tempo", action="store_true")
    args=parser.parse_args()
    rows=json.loads(args.suite.read_text())
    def evaluate(row):
        rig=ROOT/row["trial"]
        src=rig.parent
        if src.name=="stand-261125410":
            src=ROOT/"standing-set/proportion-transfer-bank/stand-261126201"
        out=args.output/row["skill"]/row["build"]
        options=[]
        if args.plan_tempo and row["skill"]=="stand":
            options=["--hold"]
        if args.plan_tempo and row["skill"] in ("open-arms","right-wave"):
            options=["--speed","0.4"]
        subprocess.run([sys.executable, ROOT/"whole_pose_trial.py",rig,src,out,
                        "--planted","--cartesian","--arm-phrase",*options],check=True,
                       env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
        r=json.loads((out/"report.json").read_text())
        verdict=verify(out/"report.json")
        return dict(skill=row["skill"],build=row["build"],peak_cm=r["tracking"]["peak_cm"],
                    final_cm=r["tracking"]["final_peak_cm"],source_peak_cm=r["generated_tracking"]["peak_cm"],
                    supported=r["sole_only_steps"],steps=r["steps"],
                    pose_violations=verdict["pose_violations"],passed=verdict["passed"])
    with ThreadPoolExecutor(args.workers) as pool:
        results=list(pool.map(evaluate,rows))
    (args.output/"suite.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
