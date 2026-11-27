"""Select whole native images with independent source groups for development."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
root=here.parent
rows=json.loads((root/"release.json").read_text())["shards"]
train=[r for r in rows if r["split"]=="train"]
development=[r for r in rows if r["split"]=="development" and r["origin"]=="matched_camera"]
assert {r["group"] for r in train}.isdisjoint(r["group"] for r in development)
rng=np.random.default_rng(261134)
sizes=Counter(r["group"] for r in train)
for split,selection in (("train",train),("development",development)):
    counts=[round(512/sizes[r["group"]]) if split=="train" else 192 for r in selection]
    images=np.lib.format.open_memmap(here/(split+".npy"),"w+",dtype=np.uint8,shape=(sum(counts),288,384,3))
    labels=[]
    i=0
    for row,count in zip(selection,counts,strict=True):
        folder=(root.parent/row["packed"]).parent
        with np.load(folder/"training.npz") as f:
            rooms,cams,times=f["rooms"],f["cameras"],f["time_s"]
            if split=="train":
                uv=f["joints_rgb_px"]
                samples=zip(rng.integers(2,size=count),rng.integers(len(times),size=count),rng.integers(len(cams),size=count))
            else:
                ticks=np.linspace(0,len(times)-1,24).round().astype(int)
                samples=((s,ticks[t],c) for s,t,c in np.ndindex(2,24,4))
            for room,t,c in samples:
                with Image.open(folder/rooms[room]/"50hz"/cams[c]/f"{t:04}.png") as img:
                    images[i]=img.convert("RGB")
                if split=="train":labels.append(uv[room,t,c])
                i+=1
    assert i==len(images)
    images.flush()
    if labels:np.save(here/"labels.npy",labels)
