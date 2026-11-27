"""Replay late arrivals against synchronized observations in two reserved rise windows."""
from collections import Counter
import json
from pathlib import Path
import argparse
import numpy as np

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--descent', action='store_true')
descent = parser.parse_args().descent
if descent:
    here = here.with_name('descent')
    here.mkdir(exist_ok=True)
bank = here.parents[1]
def read(path):
    return json.loads(path.read_text())

images = read(here/"images.json")
detections = read(here/"vitpose-predictions.json")["rows"]
weights = np.load(bank/"vitpose-fusion.npz")["weights"]
assert read(here/"vitpose-native.json")["model_hashes"] == read(bank/"vitpose-native.json")["model_hashes"]
assert set(images) == set(detections)

features = {}
for key, meta in images.items():
    for side in ("left","right"):
        poses = detections[key]
        names = [side+"_"+joint for joint in ("shoulder","elbow","wrist")]
        value = None
        if len(poses)==1 and all(name in poses[0] for name in names):
            arm = np.array([poses[0][name] for name in names])
            lengths = np.linalg.norm(np.diff(arm,axis=0),axis=1)
            if lengths.min()>=2:
                value = (arm[0,1]-arm[1:,1])/lengths.sum()
        features[meta["clip"],meta["view"],meta["source_tick"],side] = value

# Compare the latest available pair with a capture-time matched pair.
# One orbit frame is omitted per 32-frame window in the delayed conditions.
frozen = []
for clip in sorted({m["clip"] for m in images.values()}):
    ticks = sorted({m["source_tick"] for m in images.values() if m["clip"]==clip})
    assert ticks == list(range(ticks[0], ticks[0]+32))
    for lag in range(5):
        dropped = ticks[14] if lag else None
        for now in ticks[5:]:
            orbit = now-lag
            if orbit == dropped:
                orbit -= 1
            for policy in ("latest","matched"):
                front = now if policy=="latest" else orbit
                for side in ("left","right"):
                    a = features[clip,"front",front,side]
                    b = features[clip,"orbit",orbit,side]
                    value = float(np.r_[1.,a,b]@weights) if a is not None and b is not None else None
                    frozen.append(dict(clip=clip,side=side,delay_ticks=lag,omitted_orbit_tick=dropped,
                                       now=now,front=front,orbit=orbit,evidence_tick=front,
                                       policy=policy,estimate=value))
(here/"frozen.json").write_text(json.dumps(frozen))

truth = {}
for clip in {r["clip"] for r in frozen}:
    with np.load(here.parent/clip/"standing-controller-50hz-d450-world-arms2x/motion.npz") as f:
        p = f["positions_y_up"]
        assert np.allclose(np.diff(f["time_s"]), .02)
    arms = p[:,[16,18,20,17,19,21]].reshape(-1,2,3,3)
    h = (arms[:,:,2,1]-arms[:,:,0,1])/np.linalg.norm(np.diff(arms,axis=2),axis=3).sum(axis=2)
    for i,side in enumerate(("left","right")):
        truth[clip,side] = h[:,i]

summary=[]
for lag in range(5):
    for policy in ("latest","matched"):
        group = [r for r in frozen if r["delay_ticks"]==lag and r["policy"]==policy]
        for anchor in ("now","evidence_tick"):
            counts = Counter()
            errors = []
            for r in group:
                actual = truth[r["clip"],r["side"]][r[anchor]]
                est = r["estimate"]
                if est is not None:
                    errors.append(abs(est-actual))
                if est is None or abs(est)<.1:
                    counts["withheld"] += 1
                elif (est>0)==(actual>0):
                    counts["correct"] += 1
                else:
                    counts["wrong"] += 1
            summary.append(dict(delay_frames=lag,policy=policy,truth_tick=anchor,counts=counts,
                                mean_abs_error_arm_lengths=float(np.mean(errors)),
                                max_oldest_input_age_ms=max(20*(r["now"]-min(r["orbit"],r["front"])) for r in group),
                                max_answer_anchor_age_ms=max(20*(r["now"]-r["evidence_tick"]) for r in group)))
(here/"scores.json").write_text(json.dumps(summary,indent=2))
for row in summary:
    if row["delay_frames"] in (0,4): print(row)
