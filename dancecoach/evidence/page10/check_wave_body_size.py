"""Score normalized sweeps on physical builds, then check scale invariance on recovered poses."""
import json
from pathlib import Path

import numpy as np

from infer_wave_tracker import arm_relative_events

here = Path(__file__).resolve().parent
root = here.parents[1]
suite = json.loads((root / "site/6/proportioned-basics-d675-quadratic-lean.json").read_text())
camera_path = root / "motiongpt/standing-set/candidates/right-wave-261125420/standing-controller-50hz-d450/blender-views/calibration-and-joints.json"
cameras = json.loads(camera_path.read_text())["views"]


def project(xyz, camera):
    matrix = np.asarray(camera["projection"]) @ camera["world_to_camera"]
    clip = xyz @ matrix[:, :3].T + matrix[:, 3]
    return (1 + clip[:, :, :2] / clip[:, :, 3:] * [1, -1]) * np.asarray(camera["resolution"]) / 2


physical = []
for trial in suite["trials"]:
    with np.load(root / "motiongpt" / trial["trial"] / "motion.npz") as motion:
        xyz = motion["positions_y_up"][:, [17, 19, 21]][:, :, [0, 2, 1]].copy()
    xyz[:, :, 1] *= -1
    result = arm_relative_events(xyz, {v: project(xyz, cam) for v, cam in cameras.items()})
    physical.append(dict(skill=trial["skill"], build=trial["build"], trial=trial["trial"],
                         expected_cycles=2 if trial["skill"] == "right-wave" else 0, **result))

controls = {}
for name in ("stand", "bend", "raise", "wave"):
    with np.load(here / f"control-{name}-with-raise-predictions.npz") as saved:
        pixels = {v: saved[v] for v in cameras}
        xyz = saved["xyz"]
    result = arm_relative_events(xyz, pixels)
    for scale in (0.75, 1.25):
        # Algebra check only. These clips were not rendered or inferred at a new size.
        scaled = arm_relative_events(xyz * scale, pixels)
        assert scaled["intervals"] == result["intervals"]
        np.testing.assert_allclose(scaled["threshold_m"], scale * result["threshold_m"])
    controls[name] = result
assert arm_relative_events(np.full_like(xyz, np.nan), pixels)["complete_cycles"] is None
report = dict(exact_projected_physical_trials=physical, saved_rgb_predictions=controls,
              coordinate_scale_checks=[0.75, 1.25])
(here / "wave-body-size.json").write_text(json.dumps(report, indent=2) + "\n")
for r in physical:
    print(r["skill"], r["build"], r["complete_cycles"], round(r["threshold_m"], 4))
print({k: v["complete_cycles"] for k, v in controls.items()})
