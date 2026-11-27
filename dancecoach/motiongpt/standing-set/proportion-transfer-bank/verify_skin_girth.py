"""Verify the two studio captures differ only in skin deformation and compare pose recovery."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

bank = Path(__file__).resolve().parent
sys.path.insert(0, str(bank.parents[1]))
from cesium_skin import SkinGirth, skin

roots = [bank / name for name in ("camera-test", "camera-test-wider")]
captures = [r / "left-raise/capture" for r in roots]
scenes = [json.loads((p / "scene.json").read_text()) for p in captures]
for key in ("shots", "source", "tracks", "materials"):
    assert scenes[0][key] == scenes[1][key]
girth = SkinGirth(**scenes[1]["skin_girth"])
with np.load(captures[0] / "mesh.npz") as a, np.load(captures[1] / "mesh.npz") as b:
    np.testing.assert_array_equal(a["xyz"], b["xyz"])
    np.testing.assert_array_equal(a["faces"], b["faces"])
    poses = a["xyz"][:,0]
    vertices = a["vertices"][:,0]
    wider = b["vertices"][:,0]
    for pose, original, enlarged in zip(poses, vertices, wider, strict=True):
        np.testing.assert_array_equal(skin(pose,.97).astype("float32"), original)
        np.testing.assert_array_equal(skin(pose,.97,girth=girth).astype("float32"), enlarged)
    for view in ("front","orbit"):
        ref, changed = [np.load(p / (view+"-targets.npy")) for p in captures]
        np.testing.assert_array_equal(ref, changed)

# Independent single-region perturbations must combine through the existing skin weights.
pose = poses[0]
original = skin(pose,.97)
delta = {region:skin(pose,.97,girth=SkinGirth(**{region:getattr(girth,region)}))-original
         for region in ("torso","arm","leg")}
np.testing.assert_allclose(original + sum(delta.values()),skin(pose,.97,girth=girth),rtol=0,atol=1e-10)
assert all(np.any(d) for d in delta.values())

results = {}
for r in roots:
    rows = json.loads((r / "stereo-height.json").read_text())["rows"]
    phases = {}
    for name, raised in [("above",True),("at_or_below",False)]:
        subset = [s for s in rows if (s["true_height_cm"]>0)==raised]
        errors = [abs(s["height_cm"]-s["true_height_cm"]) for s in subset if s["height_cm"] is not None]
        phases[name] = dict(samples=len(subset),accepted=len(errors),mae_cm=float(np.mean(errors)) if errors else None)
    results[r.name] = phases
tick = int(np.argmax(poses[:,20,2]-poses[:,16,2]))
images = [Image.open(p/"front"/f"{tick:04d}.png").convert("RGB") for p in captures]
assert images[0].size == images[1].size
w,h = images[0].size
plate = Image.new("RGB",(2*w,h+28),"#17232c")
draw = ImageDraw.Draw(plate)
for i,(im,label) in enumerate(zip(images,("Original skin","Torso 1.30x, arms 1.20x, legs 1.18x"))):
    plate.paste(im,(i*w,28))
    draw.text((i*w+10,6),label,fill="white")
plate.save(bank/"skin-girth-comparison.png")
# Count visible clothing-color pixels using the same foreground test as the RGB cropper.
foreground_ratios = {}
for view in ("front", "orbit"):
    ratios = []
    for i in range(len(poses)):
        counts = []
        for capture in captures:
            with Image.open(capture/view/f"{i:04d}.png") as image:
                r,g,b = np.asarray(image.convert("RGB"),dtype=int).transpose(2,0,1)
            counts.append(np.count_nonzero((r-g>22) & (r-b>15)))
        assert min(counts)>0
        ratios.append(counts[1]/counts[0])
    foreground_ratios[view] = float(np.median(ratios))
summary = dict(median_visible_clothing_area_ratio=foreground_ratios,studio_ticks=len(poses),skin_girth=scenes[1]["skin_girth"],recovery=results,
               max_vertex_displacement_cm=float(100*np.linalg.norm(wider-vertices,axis=-1).max()))
(bank/"skin-girth-comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary)
