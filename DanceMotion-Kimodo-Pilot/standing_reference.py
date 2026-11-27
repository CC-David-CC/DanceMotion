"""Map 50 Hz SOMA standing references to the controller's 22 named joint slots."""
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np

JOINTS = ("Hips LeftLeg RightLeg Spine1 LeftShin RightShin Spine2 LeftFoot RightFoot "
          "Chest LeftToeBase RightToeBase Neck1 LeftShoulder RightShoulder Head LeftArm "
          "RightArm LeftForeArm RightForeArm LeftHand RightHand").split()


def convert(clip, skeleton, out):
    names = json.loads(skeleton.read_text())["names"]
    with np.load(clip) as motion:
        times = motion["time_s"]
        np.testing.assert_allclose(times, np.arange(len(times)) / 50)
        positions = motion["posed_joints"][:, [names.index(j) for j in JOINTS]]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "motion.npz", positions_y_up=positions, time_s=times, source_hz=50,
                        source_sha256=hashlib.sha256(clip.read_bytes()).hexdigest(), joints=JOINTS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("clip", "skeleton", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    convert(args.clip, args.skeleton, args.output)
