"""Undo known integer horizontal principal-point shifts for a fixed stereo rig."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from estimate import predict


def offsets(reference, current):
    result = []
    for name in ("front", "oblique"):
        old, new = reference[name], current[name]
        p, q = np.array(old["projection"]), np.array(new["projection"])
        if old["resolution"] != [320,320] or new["resolution"] != old["resolution"] or not np.allclose(old["world_to_camera"], new["world_to_camera"]):
            raise ValueError("Expected the same 320x320 camera pose")
        dx = round(160*(q[0,2]-p[0,2])/p[3,2])
        shifted = p.copy()
        shifted[0] += dx/160*p[3]
        if abs(dx) >= 320 or not np.allclose(shifted, q):
            raise ValueError("Expected an integer horizontal crop shift")
        result.append(dx)
    return result


def corrected_predictions(video, weights, reference, current):
    shifts = offsets(reference, current)
    filters = ["[0:v]format=yuv444p,split[a][b]"]
    for i, (source, shift) in enumerate(zip("ab", shifts)):
        width = 320 - abs(shift)
        start = 320*i + max(shift,0)
        filters.append(f"[{source}]crop={width}:320:{start}:0,pad=320:320:{max(-shift,0)}:0[v{i}]")
    filters.append("[v0][v1]hstack")
    with tempfile.TemporaryDirectory() as tmp:
        restored = Path(tmp)/"centered.mkv"
        subprocess.run(["ffmpeg","-v","error","-i",str(video),"-filter_complex",";".join(filters),"-c:v","ffv1",str(restored)], check=True)
        points = predict(restored, weights)
    points[:,:,:,0] += np.array(shifts)[None,:,None]
    return points


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video","weights","training_cameras","current_cameras","output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pred = corrected_predictions(args.video, args.weights, json.loads(args.training_cameras.read_text()),
                                 json.loads(args.current_cameras.read_text()))
    np.save(args.output, pred)
