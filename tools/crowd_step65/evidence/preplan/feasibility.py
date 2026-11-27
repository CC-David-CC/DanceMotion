"""Read-only Step65 layout feasibility against accepted source geometry.

This is planning analysis, not a native renderer or replacement runtime.
"""
from __future__ import annotations
import copy
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

OUT = Path(__file__).resolve().parent
WORK = OUT.parent
ROOT = WORK / "reference_project"
sys.path.insert(0, str(ROOT / "src"))
import box_stage
import recorded_motion


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    began = time.monotonic()
    original = json.loads((WORK / "step64_return/data/attribution_step64/instances.json").read_text())
    source64 = json.loads((WORK / "step64_return/data/physics_step64.json").read_text())
    request = copy.deepcopy(original)
    examples = json.loads((WORK / "step52_source/examples/instances_10.json").read_text())
    request["instances"] += copy.deepcopy(examples["instances"][3:])
    original_recompiled, source_receipt = recorded_motion.compile_instances(ROOT, original)
    assert original_recompiled == source64, "Recompiled Step64 source is not identical to accepted return"
    two = copy.deepcopy(original)
    two["instances"] = [{**copy.deepcopy(e), "translation_xy_m": [0.,0.]} for e in original["instances"][:2]]
    source2, _ = recorded_motion.compile_instances(ROOT, two)
    rig = box_stage.make_dancer()
    capsules = box_stage.body_capsules(rig)
    base_boxes = {e["trial"]: [] for e in two["instances"]}
    floor = {e["trial"]: float("inf") for e in two["instances"]}
    for frame in source2["frames"]:
        for person, entry in zip(frame["people"], two["instances"]):
            positions, rotations = rig.forward(person["local_rotations"], person["root_position"])
            surface = box_stage.evaluate_surface(positions, rotations, capsules)
            base_boxes[entry["trial"]].append(box_stage.surface_box(positions, surface, capsules))
            floor[entry["trial"]] = min(floor[entry["trial"]], surface["minimum_clearance"])
        if frame["frame"] % 350 == 0:
            print(f"BASE_ENVELOPES frame={frame['frame']} elapsed={time.monotonic()-began:.1f}s", flush=True)
    base_boxes = {k: np.asarray(v) for k,v in base_boxes.items()}
    np.savez(OUT / "base_envelopes.npz", **base_boxes)
    summary = {k: {"global_low": v[:,0,:].min(axis=0).tolist(), "global_high": v[:,1,:].max(axis=0).tolist(),
                   "minimum_surface_floor_clearance_m": floor[k]} for k,v in base_boxes.items()}
    (OUT / "source_envelopes.json").write_text(json.dumps(summary, indent=2)+"\n")
    print("BASE_SUMMARY",json.dumps(summary), flush=True)
    result = evaluate(request, base_boxes, source2["stage"])
    result["source_inputs"] = source_receipt["input_sha256"]
    result["step64_source_sha256"] = digest(WORK / "step64_return/data/physics_step64.json")
    result["original_three_recompiled_equal_accepted_source"] = True
    result["request"] = request
    (OUT / "original_slots_candidate.json").write_text(json.dumps(result, indent=2)+"\n")
    print("CANDIDATE",json.dumps({k:v for k,v in result.items() if k not in ("source_inputs","request")}))


def evaluate(request, base_boxes, stage):
    entries = request["instances"]
    boxes = np.stack([base_boxes[e["trial"]] + np.array([*e["translation_xy_m"],0.])[None,None,:]
                      for e in entries], axis=1)
    pairs = []
    for a,b in itertools.combinations(range(len(entries)), 2):
        gap = np.maximum(boxes[:,a,0,:]-boxes[:,b,1,:], boxes[:,b,0,:]-boxes[:,a,1,:]).max(axis=1)
        at = int(np.argmin(gap))
        pairs.append({"ids":[entries[a]["id"],entries[b]["id"]], "minimum_axis_separation_m":float(gap[at]),
                      "at_source_frame":at+1})
    pair_min = min(pairs,key=lambda x:x["minimum_axis_separation_m"])
    lows, highs = boxes[:,:,0,:], boxes[:,:,1,:]
    wall = np.stack([lows[:,:,0]+8,8-highs[:,:,0],lows[:,:,1]+6,6-highs[:,:,1],4-highs[:,:,2]])
    min_wall = float(wall.min())
    corners = np.stack([np.stack([boxes[:,:,b[i],i] for i in range(3)],axis=-1)
                        for b in itertools.product([0,1],repeat=3)],axis=2)
    cameras = {}
    for cam in stage["capture_rig"]["cameras"]:
        matrix = np.asarray(box_stage.camera_matrix(cam))
        delta = corners - matrix[:3,3]
        local = np.einsum("...j,jk->...k", delta, matrix[:3,:3])
        z = -local[:,:,:,2]
        w,h = stage["capture_rig"]["resolution"]
        focal = w * stage["capture_rig"]["lens_mm"] / stage["capture_rig"]["sensor_width_mm"]
        u = w/2 + focal * local[:,:,:,0]/z
        v = h/2 - focal * local[:,:,:,1]/z
        margin = np.minimum.reduce([u/w,1-u/w,v/h,1-v/h])
        at = np.unravel_index(np.argmin(margin),margin.shape)
        cameras[cam["id"]] = {"minimum_normalized_margin":float(margin[at]),"at_source_frame":int(at[0])+1,
                               "actor_id":entries[at[1]]["id"],"corner_index":int(at[2]),
                               "u_range_px":[float(u.min()),float(u.max())],
                               "v_range_px":[float(v.min()),float(v.max())],
                               "depth_range_m":[float(z.min()),float(z.max())]}
    return {"native_execution_performed":False,"source_samples":len(boxes),"person_states":boxes.shape[0]*boxes.shape[1],
            "minimum_pair":pair_min,"pair_bounds":pairs,
            "minimum_wall_ceiling_clearance_m":min_wall,"fixed_cameras":cameras,
            "global_low_m":lows.min(axis=(0,1)).tolist(),"global_high_m":highs.max(axis=(0,1)).tolist(),
            "passes_pair_0_2m":pair_min["minimum_axis_separation_m"]>=.2,
            "passes_wall_0_2m":min_wall>.2,
            "passes_fixed_camera_5pct":all(v["minimum_normalized_margin"]>.05 for v in cameras.values())}


if __name__ == "__main__":
    main()
