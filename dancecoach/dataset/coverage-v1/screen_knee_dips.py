"""Screen raw MotionGPT proposals before retargeting them to a planted rig."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "motiongpt"))
from run_standing_suite import measure


def main():
    released = {s["group"] for s in json.loads((ROOT / "release.json").read_text())["shards"]}
    seen = set()
    rows = []
    for bank in ("lower-body-sources", "knee-dip-sources"):
        for path in sorted((ROOT / bank / "knee-bend").glob("*/motion.npz")):
            with np.load(path) as raw:
                pose = raw["positions_y_up"]
            digest = hashlib.sha256(pose.tobytes()).hexdigest()
            result = measure("knee-bend", pose)
            rows.append(dict(path=str(path.relative_to(ROOT)), sha256=digest,
                             released=digest in released, duplicate=digest in seen, **result))
            seen.add(digest)
    accepted = [r["path"] for r in rows if r["action_pass"] and r["in_place"]
                and not r["released"] and not r["duplicate"]]
    report = dict(proposals=len(rows), distinct=len(seen), candidates=accepted, rows=rows)
    (ROOT / "knee-dip-source-screen.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["proposals"], report["distinct"], accepted)


if __name__ == "__main__":
    main()
