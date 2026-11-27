"""Stage verified geometry and keep a bounded render queue on llm-60."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

here=Path(__file__).resolve().parent
repo=here.parents[2]
base=here.relative_to(repo)
remote="dancecoach-planted-capture"


def run(row):
    relative=base/"shards"/row["shard"]
    folder=repo/relative
    result=folder/"completion.json"
    if result.is_file():return
    if not (folder/"motion-check.json").exists():
        subprocess.run([sys.executable,here.parent/"capture_planted.py",repo/row["trial"],folder,"--prepare-only"],
                       check=True,env=dict(os.environ,OPENBLAS_NUM_THREADS="1"))
    subprocess.run(["rsync","-aR",str(relative)+"/","llm-60:"+remote+"/"],cwd=repo,check=True)
    subprocess.run(["ssh","llm-60",f"cd {remote} && bash {base}/render_shard.sh {relative} {row['path_seed']} {row.get('views',4)}"],check=True)
    subprocess.run(["rsync","-az","--include=*/","--include=*.json","--include=*.npz","--exclude=*",
                    f"llm-60:{remote}/{relative}/",str(folder)+"/"],check=True)
    import numpy as np
    checks=json.loads((folder/"capture-check.json").read_text())
    quality=json.loads((folder/"view-quality.json").read_text())
    with np.load(folder/"training.npz") as data:
        assert data["group"].item()==row["group"]
        assert data["rgb"].shape[:3]==(2,row["frames"],row.get("views",4))
    images=sum(c["images"] for c in checks.values())
    assert images==2*row.get("views",4)*row["frames"]
    assert sum(c["samples"] for c in quality.values())==22*images
    result.write_text(json.dumps(dict(shard=row["shard"],images=images,group=row["group"],
                                      originals=f"llm-60:{remote}/{relative}"),indent=2)+"\n")
    print(row["shard"],images,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--manifest",default="shards.json")
    args=p.parse_args()
    rows=json.loads((here/args.manifest).read_text())
    # Interleave skills so an incremental release already spans the curriculum.
    rows.sort(key=lambda r:(["train","development","test"].index(r["split"]),
                            ["baseline","small","large"].index(r["build"]),r["skill"]))
    with ThreadPoolExecutor(args.workers) as pool:list(pool.map(run,rows))
