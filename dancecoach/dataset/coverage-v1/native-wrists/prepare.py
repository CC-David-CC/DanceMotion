"""Extract matching native and packed-resolution crops for the two wrist refiners."""
from pathlib import Path
import json
import hashlib
import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
root = here.parent
release = json.loads((root/"release.json").read_text())
rng = np.random.default_rng(261133)
baseline = root/"development-baseline/coverage_v1"
assert hashlib.sha256((baseline/"pixels.npy").read_bytes()).hexdigest() == (baseline/"SHA256SUMS").read_text().split()[0]
dev = [r for r in release["shards"] if r["split"]=="development" and r["origin"]=="matched_camera"]
pred = np.split(np.load(baseline/"pixels.npy"), len(dev))
for split in ("train","development"):
    crops, coarse, targets, offsets = [], [], [], []
    rows = [r for r in release["shards"] if r["split"]=="train"] if split=="train" else dev
    for i,row in enumerate(rows):
        folder=(root.parent/row["packed"]).parent
        with np.load(folder/"training.npz") as f:
            rooms,cams=f["rooms"],f["cameras"]
            n=len(f["time_s"])
            packed=f["rgb"]
            if split=="train":
                uv=f["joints_rgb_px"]*6
                samples = zip(rng.integers(2,size=128),rng.integers(n,size=128),rng.integers(len(cams),size=128))
            else:
                ticks=np.linspace(0,n-1,24).round().astype(int)
                samples = np.ndindex(2,24,len(cams))
            for room,k,c in samples:
                t=k if split=="train" else ticks[k]
                pos=uv[room,t,c,-2:] if split=="train" else pred[i][room,k,c,-2:]
                with Image.open(folder/rooms[room]/"50hz"/cams[c]/f"{t:04}.png") as im:
                    image=im.convert("RGB")
                low=Image.fromarray(packed[room,t,c]).resize(image.size,Image.Resampling.BILINEAR)
                for wrist in pos:
                    noise=rng.uniform(-22,22,2) if split=="train" else 0
                    origin=np.floor(wrist+noise).astype(int)-32
                    box=(*origin,*(origin+64))
                    crops.append(np.asarray(image.crop(box)))
                    coarse.append(np.asarray(low.crop(box)))
                    offsets.append(origin)
                    if split=="train": targets.append(wrist-origin)
    np.savez(here/(split+".npz"),native=crops,low=coarse,origin=offsets,**({"targets":targets} if targets else {}))
