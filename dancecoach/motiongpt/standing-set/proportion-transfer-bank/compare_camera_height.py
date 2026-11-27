"""Compare the same 58 realized poses under a single oblique camera relocation."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

bank = Path(__file__).resolve().parent
layouts = [bank / name for name in ("camera-test", "camera-test-rotated")]

def read(path):
    return json.loads(path.read_text())

def collect(layout):
    capture = layout / "left-raise/capture"
    estimates = read(layout / "stereo-height.json")
    native = read(layout / "vitpose-native.json")
    predictions = {r["case"]: r["poses"] for r in native["rows"]}
    shots = read(capture / "scene.json")["shots"]
    with np.load(capture / "mesh.npz") as mesh:
        xyz = mesh["xyz"][:,0]
    errors = {}
    for s in shots:
        tick = s["tick"]
        if xyz[tick,20,2] <= xyz[tick,16,2]:
            continue
        matrix = np.array(s["K"]) @ np.array(s["world_to_camera_cv"])[:3]
        poses = predictions[f"{s['view']}-{tick:04d}.png"]
        for label, coco, joint in [("shoulder",5,16), ("wrist",9,20)]:
            if len(poses) == 1 and poses[0]["scores"][coco] >= .2:
                projected = matrix @ np.r_[xyz[tick,joint], 1]
                error = np.linalg.norm(projected[:2]/projected[2] - poses[0]["points"][coco])
                errors.setdefault((s["view"],label), []).append(error)
    phases = {}
    for phase, above in (("above_shoulder",True), ("at_or_below",False)):
        rows = [r for r in estimates["rows"] if (r["true_height_cm"] > 0) == above]
        accepted = [r for r in rows if r["height_cm"] is not None]
        err = [abs(r["height_cm"]-r["true_height_cm"]) for r in accepted]
        phases[phase] = dict(total=len(rows), accepted=len(err),
                             mean_abs_height_error_cm=float(np.mean(err)) if err else None)
    return dict(phases=phases, peak=estimates["truth_peak"],
                above_shoulder_pixel_errors={f"{v}_{j}":dict(count=len(e),median_px=float(np.median(e)))
                                             for (v,j),e in errors.items()}), shots, xyz, native["model_hashes"]

results = [collect(layout) for layout in layouts]
first,second = results
np.testing.assert_array_equal(first[2], second[2])
assert first[3] == second[3]
front_images = 0
for a,b in zip(first[1],second[1], strict=True):
    assert all(a[k]==b[k] for k in ("view","tick","source_tick","time_s","K"))
    if a["view"] == "front":
        assert a == b
        rel = f"left-raise/capture/front/{a['tick']:04d}.png"
        with Image.open(layouts[0]/rel) as before, Image.open(layouts[1]/rel) as after:
            np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
        front_images += 1
    else:
        c0,c1 = [np.linalg.inv(s["world_to_camera_cv"])[:3,3] for s in (a,b)]
        np.testing.assert_allclose(c0[2],c1[2],atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(c0),np.linalg.norm(c1))
        assert np.linalg.norm(c0-c1)>1
out = dict(front_images_verified_identical=front_images, orbit_rotation_degrees=110,
           layouts={p.name:r[0] for p,r in zip(layouts,results)})
(bank/"camera-height-comparison.json").write_text(json.dumps(out,indent=2)+"\n")
for name, layout in out["layouts"].items():
    print(name,layout["phases"],layout["above_shoulder_pixel_errors"])
