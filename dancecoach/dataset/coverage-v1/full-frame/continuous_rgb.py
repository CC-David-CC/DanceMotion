"""Stage only clean RGB of the five matched development performances in time order."""
from pathlib import Path
import json
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
root=here.parent
dev=[r for r in json.loads((root/"release.json").read_text())["shards"]
     if r["split"]=="development" and r["origin"]=="matched_camera"]
out=here/"continuous"
out.mkdir(exist_ok=True)
rgb=np.lib.format.open_memmap(out/"development.npy","w+",dtype=np.uint8,
    shape=(sum(r["images"] for r in dev),288,384,3))
i=0
for row in dev:
    folder=(root.parent/row["packed"]).parent
    with np.load(folder/"training.npz") as f:
        for room in f["rooms"]:
            for t in range(len(f["time_s"])):
                for camera in f["cameras"]:
                    with Image.open(folder/room/"50hz"/camera/f"{t:04}.png") as im:
                        rgb[i]=im.convert("RGB")
                    i+=1
assert i==len(rgb)
rgb.flush()
