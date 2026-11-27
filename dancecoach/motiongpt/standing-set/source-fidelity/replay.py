"""Replay training wave with the original body target or original phrase timing."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
motion=here.parents[1]
root=motion.parents[1]
capture=root/"dancecoach/dataset/coverage-v1"
rows=[r for r in json.loads((capture/"shards.json").read_text()) if r["split"]=="train" and r["skill"]=="right-wave"]
def run(job):
    r,variant=job
    original=json.loads((capture/"shards"/r["shard"]/"controller-report.json").read_text())
    out=here/variant/r["build"]
    args=([ "--speed",str(original["playback_speed"])] if variant!="original-tempo" else ["--arm-phrase"])
    if variant=="generated-body-original-tempo":args=[]
    if variant=="motion-contacts":args=["--motion-contacts"]
    if variant=="source-foot-placement":args.append("--source-stance")
    subprocess.run([sys.executable,motion/"whole_pose_trial.py",original["rig"],original["source"],out,
                    "--planted","--cartesian",*args],check=True,cwd=root)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(run,[(r,v) for v in (sys.argv[1:] or ("generated-body","original-tempo","source-foot-placement")) for r in rows]))
