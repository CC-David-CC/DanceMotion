"""Attribute the held-torso timing discrepancy by replacing measured components in replay."""
import json

import numpy as np

from count_observed_waves import here
from stream_wave_counter import StandingWaveCounter

site = here.parents[2] / "site/6"
folder = here / "arm-heatmap-transfer/held-torso/background-weights"


def replay(track):
    counter = StandingWaveCounter()
    pairs = []
    samples = []
    for tick, joints in enumerate(track):
        pair = counter.observe(joints)
        if pair:
            pairs.append(pair)
        if tick in (162, 163, 172, 173):
            left, shoulder, elbow, wrist = joints
            position = float((wrist - shoulder)[:2] @ counter.axis)
            samples.append(dict(t=tick/50, valid_joints=np.isfinite(joints).all(axis=1).tolist(), wrist_above_elbow_cm=float(100*(wrist[2]-elbow[2])) if np.isfinite(wrist[2]+elbow[2]) else None,
                                lateral_position_cm=100*position if np.isfinite(position) else None, low_cm=None if counter.low is None else 100*counter.low,
                                high_cm=None if counter.high is None else 100*counter.high, direction=counter.direction))
    return dict(pairs=pairs, samples=samples)


def main():
    with np.load(folder / "original-arm-flow.npz") as data:
        observed = data["xyz"].copy()
    with np.load(folder / "ensemble-wrists.npz") as data:
        observed[:, 3] = data["blended"]
    trial, = (here / "composed-held-first").glob("*body1.1*")
    with np.load(trial / "motion.npz") as data:
        truth = data["positions_y_up"][:, [16,17,19,21]][:,:,[0,2,1]].copy()
        truth[:,:,1] *= -1
    replacements = {
        "horizontal wrist": [(3, 0), (3, 1)],
        "horizontal right shoulder": [(1, 0), (1, 1)],
        "both horizontal shoulders": [(j, k) for j in (0, 1) for k in (0, 1)],
        "height gate": [(2, 2), (3, 2)],
        "horizontal wrist and shoulders": [(j, k) for j in (0, 1, 3) for k in (0, 1)],
    }
    rows = {"observed": replay(observed), "reference": replay(truth)}
    for name, coordinates in replacements.items():
        track = observed.copy()
        for joint, axis in coordinates:
            valid = np.isfinite(track[:, joint, axis])
            track[valid, joint, axis] = truth[valid, joint, axis]
        rows[name] = replay(track)
    fallback_runs = {}
    for path in sorted((here / "arm-heatmap-transfer").glob("*/background-weights/ensemble-wrists.npz")):
        with np.load(path) as data:
            wrist = data["blended"]
        with np.load(path.with_name("original-arm-flow.npz")) as data:
            track = data["xyz"].copy()
        with np.load(path.with_name("varied-arm-flow.npz")) as data:
            elbow = data["xyz"][:, 2]
        track[:, 3] = wrist
        replace = ~np.isfinite(track[:, 2]).all(axis=1) & np.isfinite(elbow).all(axis=1)
        track[replace, 2] = elbow[replace]
        counter = StandingWaveCounter()
        pairs = [pair for frame in track if (pair := counter.observe(frame)) is not None]
        fallback_runs[path.parents[1].name] = dict(pairs=pairs, filled_frames=int(replace.sum()))
    frozen = here / "arm-heatmap-transfer/elbow-fallback.json"
    frozen.write_text(json.dumps(fallback_runs, indent=2) + "\n")
    fallback_runs = json.loads(frozen.read_text())
    refs = json.loads((site / "wave-wrist-ensemble.json").read_text())["scenes"]
    for scene, run in fallback_runs.items():
        ref = refs[scene]["reference"]
        run["timing_pass"] = len(ref) == len(run["pairs"]) and bool(np.max(np.abs(np.subtract(ref, run["pairs"]))) <= .100001)
        print(scene, run)
    result = dict(elbow_fallback=fallback_runs, method="Diagnostic using simulator truth at available coordinates. Preserve missing measurements and rerun the entire streaming counter including initial axis estimation. Horizontal shoulder substitutions affect both axis and wrist origin. Extrema in samples are recorded after the tick.", results=rows)
    (site / "wave-late-crossing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, row in rows.items():
        print(name, row["pairs"], row["samples"][1])


if __name__ == "__main__":
    main()
