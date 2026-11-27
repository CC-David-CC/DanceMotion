"""Create nested source-disjoint MuJoCo training sets for the geometry depth experiment."""
import hashlib
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
bank=here.parents[1]/"motiongpt/standing-set"
out=here/"motion-coverage"
groups=set()
for path in (here/"held-out.npz",here.parents[1]/"dataset/prompt-studio/left-test-461/eight/packed.npz"):
    with np.load(path) as f:
        groups.add(str(f["group"]))
sources=[bank/"raise-right",bank/"held-out-raises/raise-left",bank/"candidates/raise-left-261125470",
         bank/"candidates/raise-right-261125471",bank/"candidates/stand-261125410",
         bank/"candidates/right-wave-261125420",bank/"candidates/open-arms-261125411",
         *sorted((bank/"clearance-bank").glob("clearance-*"))]
manifest=[]
for src in sources:
    with np.load(src/"motion.npz") as f:
        group=hashlib.sha256(f["positions_y_up"].tobytes()).hexdigest()
    if group in groups:
        continue
    groups.add(group)
    trial=src/"standing-controller-50hz-d450-world-arms2x"
    with np.load(trial/"motion.npz") as f:
        xyz=f["positions_y_up"][...,[0,2,1]]*[1,-1,1]
    # Equal temporal sample count per performance keeps each source equally likely.
    ticks=np.linspace(0,len(xyz)-1,100).round().astype(int)
    filename=f"take-{len(manifest):02d}.npz"
    np.savez_compressed(out/filename,xyz=xyz[ticks],group=group,ticks=ticks)
    manifest.append(dict(file=filename,source=str(src.relative_to(bank)),sha256=group,
                         prompt=json.loads((src/"generation.json").read_text())["prompt"],frames=len(xyz)))
    if len(manifest)==8:
        break
assert len(manifest)==8
(out/"sources.json").write_text(json.dumps(manifest,indent=2))
