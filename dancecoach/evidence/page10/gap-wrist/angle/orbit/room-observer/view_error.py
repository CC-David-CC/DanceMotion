"""Attribute wrist error to camera observations by substituting one reference view."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def triangulate(matrices, pixels):
    equations = np.concatenate([point[:, None]*matrix[2] - matrix[:2]
                                for point, matrix in zip(pixels, matrices)])
    _, _, vt = np.linalg.svd(equations)
    return vt[-1, :3]/vt[-1, 3]


def projection(view, tick):
    extrinsic = np.asarray(view["world_to_camera"])
    clip = view["projection"] @ (extrinsic[tick] if extrinsic.ndim == 3 else extrinsic)
    return np.stack([160*(clip[3]+clip[0]), 160*(clip[3]-clip[1]), clip[3]])


def evaluate(take):
    rig = json.loads((HERE.parent/take/"cameras.json").read_text())
    motion = HERE.parents[5]/rig["trial"]/"motion.npz"
    assert hashlib.sha256(motion.read_bytes()).hexdigest() == rig["motion_sha256"]
    with np.load(motion) as m:
        arm = m["positions_y_up"][:, [17,19,21]][:,:,[0,2,1]] * [1,-1,1]
        np.testing.assert_allclose(m["time_s"],rig["time_s"])
    lengths = np.linalg.norm(np.diff(arm, axis=1),axis=-1).sum(axis=1)
    predictions = []
    for style in ("mixed", "mirrored"):
        with np.load(HERE/"textures"/style/f"pred-{take}-room.npz") as stored:
            predictions.append(stored["xy"][:,:,5])
    agreement = np.linalg.norm(predictions[0]-predictions[1],axis=-1) <= 4
    rows = []
    with np.load(HERE/take/"frozen-room-textures.npz") as archive:
        for i,t in enumerate(archive["ticks"]):
            matrices = [projection(rig["views"][view], t) for view in ("front","oblique")]
            wrist = arm[t,2]
            projected = np.array([matrix @ np.r_[wrist,1.] for matrix in matrices])
            reference = projected[:,:2]/projected[:,2,None]
            np.testing.assert_allclose(triangulate(matrices,reference),wrist,atol=1e-8)
            pred = archive["pixels"][:,i,1]
            result = dict(tick=int(t), orbit_deg=rig["angle_deg"][t], arm_length_m=float(lengths[t]))
            for v,name in enumerate(("front","oblique")):
                result[name+"_agrees"] = bool(agreement[v,i])
            # Match samples across all three reconstructions, including the original fusion gate.
            if np.isfinite(archive["raw"][i,1]).all():
                for name, points in [("both_measured",pred),("reference_front",[reference[0],pred[1]]),
                                     ("reference_oblique",[pred[0],reference[1]])]:
                    xyz = triangulate(matrices,points)
                    result[name] = float(np.linalg.norm(xyz-wrist)/lengths[t])
            rows.append(result)
    return rows


if __name__ == "__main__":
    takes = {take:evaluate(take) for take in ("right912small","wave914small")}
    summary = []
    for take,rows in takes.items():
        for lo,hi in [(0,30),(30,60),(60,91)]:
            group = [r for r in rows if lo <= r["orbit_deg"] < hi]
            kept = [r for r in group if "both_measured" in r]
            values = {k:float(np.mean([r[k] for r in kept])) if kept else None
                      for k in ("both_measured","reference_front","reference_oblique")}
            summary.append(dict(take=take,range_deg=[lo,hi],sampled=len(group),paired=len(kept),
                                front_agrees=sum(r["front_agrees"] for r in group),
                                oblique_agrees=sum(r["oblique_agrees"] for r in group),mean_error_arm_lengths=values))
    report = dict(method="Right wrist, 5 Hz. Frozen agreement-filtered texture model pair, supplied camera poses, linear triangulation. Right arm length is measured from the realized simulator shoulder, elbow and wrist for scoring. Reference substitutions are evaluator-only diagnostics on paired samples. Orbit offset changes with gesture phase; these bins do not isolate angle causally.", summary=summary, ticks=takes)
    path = HERE.parents[5]/"site/10/wrist-track/view-error.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    for row in summary:
        print(row["take"],row["range_deg"],row["paired"],row["sampled"],
              [round(v,3) if v is not None else None for v in row["mean_error_arm_lengths"].values()])
