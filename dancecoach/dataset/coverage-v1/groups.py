"""Queue composed scenes as their two source shards become available."""
from pathlib import Path
import subprocess
import json
import time

here=Path(__file__).resolve().parent
repo=here.parents[2]
base=str(here.relative_to(repo))
remote="dancecoach-planted-capture"
rows=json.loads((here/"shards.json").read_text())
index={(r["split"],r["skill"],r["build"]):r for r in rows}
jobs=[("train-raises","train","raise-left","baseline","raise-right","baseline",None),
      ("train-open-wave","train","open-arms","small","right-wave","large",202),
      ("development-wave-raise","development","right-wave","baseline","raise-left","baseline",303),
      ("test-wave-raise","test","right-wave","baseline","raise-left","baseline",404)]
for name,split,first,build1,second,build2,seed in jobs:
    p=index[(split,first,build1)]
    q=index[(split,second,build2)]
    group=f"{base}/groups/{name}"
    local=repo/group
    local.mkdir(parents=True,exist_ok=True)
    if (local/"group-check.json").is_file():continue
    for row in (p,q):
        marker=here/"shards"/row["shard"]/"completion.json"
        while not marker.is_file():time.sleep(10)
    layout="" if seed is None else f"--cuda --layout-seed {seed}"
    flags=f'-- {layout} "$PWD/{base}/shards/{p["shard"]}" "$PWD/{base}/shards/{q["shard"]}" "$out"'
    cmd=f'''set -e
cd {remote}
export PYTHONPATH="$PWD/.venv/lib/python3.14/site-packages"
out="$PWD/{group}"
mkdir -p "$out"
for room in studio rehearsal; do
    if [ ! -s "$out/$room/scene.json" ]; then
        blender -b --python-use-system-env -t 3 --python-exit-code 1 -P {base}/compose_group.py {flags} "$room" > "$out/$room.log" 2>&1
    fi
done
.venv/bin/python {base}/pack_group.py "$out"
'''
    subprocess.run(["ssh","llm-60",cmd],check=True)
    subprocess.run(["rsync","-az","--include=*/","--include=*.npz","--include=*.json","--exclude=*",
                    f"llm-60:{remote}/{group}/",str(local)+"/"],check=True)
    print(name,json.loads((local/"group-check.json").read_text())["rooms"],flush=True)
