"""Export Kimodo reference poses on a 50 Hz grid, holding the final pose to clip end."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def export(folder, output):
    source = json.loads((folder / "report.json").read_text())
    skeleton = json.loads((folder / "skeleton.json").read_text())
    rest = np.asarray(skeleton["neutral_joints"])
    output.mkdir(parents=True, exist_ok=True)
    report = {"source_hz": source["fps"], "reference_hz": 50, "clips": []}
    for clip in source["clips"]:
        name = f"empty-{clip['seed']}.npz"
        with np.load(folder / name) as data:
            local = data["local_rot_mats"]
            times = np.arange(len(local)) / source["fps"]
            ticks = np.arange(int(np.ceil(len(times) * 50 / source["fps"]))) / 50
            at = np.minimum(ticks, times[-1])
            rotations = np.stack([
                Slerp(times, Rotation.from_matrix(local[:, j]))(at).as_matrix()
                for j in range(len(rest))
            ], axis=1)
            root = np.column_stack([np.interp(at, times, x) for x in data["root_positions"].T])
            world = np.empty_like(rotations)
            xyz = np.empty((len(ticks), len(rest), 3))
            for j, parent in enumerate(skeleton["parents"]):
                if parent == -1:
                    world[:, j] = rotations[:, j]
                    xyz[:, j] = root
                else:
                    world[:, j] = world[:, parent] @ rotations[:, j]
                    xyz[:, j] = xyz[:, parent] + world[:, parent] @ (rest[j] - rest[parent])
            nearest = np.rint(ticks * source["fps"]).astype(int)
            common = (nearest < len(times)) & np.isclose(ticks * source["fps"], nearest)
            err = np.linalg.norm(xyz[common] - data["posed_joints"][nearest[common]], axis=-1)
            assert np.isfinite(xyz).all() and err.max() < 2e-4
            np.savez_compressed(output / name, time_s=ticks, root_positions=root,
                                local_rot_mats=rotations, posed_joints=xyz)
            report["clips"].append(dict(file=name, samples=len(ticks), common_ticks=int(common.sum()),
                                        final_hold_ticks=int((ticks > times[-1]).sum()),
                                        common_tick_max_error_m=float(err.max())))
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
