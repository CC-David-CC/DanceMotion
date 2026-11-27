"""Vary studio background frequency, contrast and perspective at fixed pose and budget."""
from pathlib import Path
import json
import cv2
import numpy as np

here = Path(__file__).resolve().parent
orbit = here.parents[2]
bank = orbit/"wrist-heatmap/textures"
rng = np.random.default_rng(261125917)
yy,xx = np.mgrid[:320,:320]
with np.load(bank/"training.npz") as source:
    panels, labels = source["x"], source["xy"]
for i,row in enumerate(json.loads((bank/"panels.json").read_text())):
    if not row["textured"]:
        continue
    bgr = cv2.imread(str(orbit.parent/row["source"]))
    mask = (bgr==[201,195,188]).all(axis=-1)
    regions = []
    for _ in range(2):
        field = np.full((320,320),rng.uniform(40,215))
        for n in (4,16,64):
            noise = rng.normal(0,rng.uniform(2,18),(n,n))
            field += cv2.resize(noise,(320,320),interpolation=cv2.INTER_CUBIC)
        phase = xx*rng.uniform(-.12,.12)+yy*rng.uniform(-.12,.12)
        field += rng.uniform(0,40)*np.cos(phase)
        regions.append(field)
    texture = np.where(yy>rng.uniform(100,230)+(xx-160)*rng.uniform(-.2,.2),*regions)
    bgr[mask] = texture[mask].clip(0,255).astype(np.uint8)[:,None]
    encoded = cv2.imencode(".png",bgr)[1]
    panels[i] = cv2.resize(cv2.imdecode(encoded,cv2.IMREAD_GRAYSCALE),(160,160),interpolation=cv2.INTER_AREA)
np.savez_compressed(here/"training.npz",x=panels,xy=labels)
