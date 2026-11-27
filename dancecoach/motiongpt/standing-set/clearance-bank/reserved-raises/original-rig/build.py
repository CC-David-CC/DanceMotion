"""Capture the same reserved source ticks from the original training camera layout."""
import hashlib
import json
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from capture import capture

images={}
for run in json.loads((here.parent/"results.json").read_text()):
    if not run["qualified"]:continue
    clip=f"reserved-{run['seed']}"
    folder=here/clip
    folder.mkdir(exist_ok=True)
    src=here.parent/clip
    capture(folder,src/"standing-controller-50hz-d450-world-arms2x/motion.npz",run)
    shots=json.loads((folder/"capture/scene.json").read_text())["shots"]
    other=json.loads((src/"capture/scene.json").read_text())["shots"]
    for s,o in zip(shots,other,strict=True):
        assert all(s[k]==o[k] for k in ("tick","view","source_tick","time_s","K"))
        assert s["world_to_camera_cv"]!=o["world_to_camera_cv"]
        key=hashlib.sha256(f"{clip}/{s['tick']}/{s['view']}/original".encode()).hexdigest()+".png"
        images[key]=dict(clip=clip,tick=s["tick"],view=s["view"])
(here/"images.json").write_text(json.dumps(images))
