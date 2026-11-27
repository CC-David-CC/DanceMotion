"""Repeat identical simulated raises at three positions on the floor."""
import json
from pathlib import Path
import sys

import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "observer/single_view"))
from triangulate import reconstruct


def project(xyz, camera):
    matrix = np.array(camera["projection"]) @ camera["world_to_camera"]
    clip = xyz @ matrix[:, :3].T + matrix[:, 3]
    assert (clip[..., 3] > 0).all()
    ndc = clip[..., :2] / clip[..., 3:]
    return (1 + ndc * [1, -1]) * 0.5 * camera["resolution"]


options = webdriver.ChromeOptions()
options.add_argument("--headless=new")
options.add_argument("--no-sandbox")
results = {}
with webdriver.Chrome(service=Service("/snap/bin/chromium.chromedriver"), options=options) as browser:
    browser.get("https://arpa.net.ai/dancecoach/9/live/")
    for path in sorted((root / "motiongpt/standing-set/raise-right").glob("*-body*-scaled-gains/blender-views/calibration-and-joints.json")):
        calibration = json.loads(path.read_text())
        cameras = calibration["views"]
        trial = path.parents[1]
        with np.load(trial / "motion.npz") as motion:
            xyz = motion["positions_y_up"][:, [17, 19, 21]][:, :, [0, 2, 1]].copy()
        xyz[..., 1] *= -1
        row = {}
        for delta in (0, -1, 1):
            translated = xyz + [0, delta, 0]
            pixels = {name: project(translated, cam) for name, cam in cameras.items()}
            error = np.linalg.norm(reconstruct(pixels, cameras) - translated, axis=-1)
            assert error.max() < 1e-5
            sample = dict(stereo_max_error_m=float(error.max()))
            for name, projected in pixels.items():
                cam = cameras[name]
                if delta == 0:
                    np.testing.assert_allclose(projected, np.array(cam["pixels"])[:, [17, 19, 21]], atol=1e-4)
                values = browser.execute_async_script("""
                    const [frames, size, done] = arguments;
                    import('./projected-arm.js').then(({projectedArmRise}) => done(frames.map(
                        ([right_shoulder,right_elbow,right_wrist]) =>
                        projectedArmRise({right_shoulder,right_elbow,right_wrist},'right',...size))));
                """, (projected / cam["resolution"]).tolist(), cam["resolution"])
                valid = np.array(values, dtype=float)
                sample[name] = dict(frames=len(values), measured=int(np.isfinite(valid).sum()),
                                    peak=float(np.nanmax(valid)))
            row[delta] = sample
        results[trial.name] = row
assert len(results) == 2
Path(__file__).with_name("arm-distance.json").write_text(json.dumps({
    "input": "Exact projected landmarks from identical realized right raises translated along Blender world Y. Positive translation approaches the fixed front camera. Stereo uses exact synchronized pixels even outside the image.",
    "floor_translation_m": results}, indent=2) + "\n")
