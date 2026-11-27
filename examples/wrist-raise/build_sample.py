"""Extract every tenth synchronized image from the public synthetic release."""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
destination = Path(sys.argv[2])
destination.mkdir(parents=True, exist_ok=True)
rows = json.loads((root / 'coverage-v1/release.json').read_text())['shards']
for row in rows:
    with np.load(root / row['packed']) as pack:
        np.savez_compressed(
            destination / (row['shard'] + '.npz'),
            rgb=pack['rgb'][:, ::10], joints_rgb_px=pack['joints_rgb_px'][:, ::10],
            K_rgb=pack['K_rgb'][:, ::10], cv=pack['cv'][:, ::10],
            xyz=pack['xyz'][::10], time_s=pack['time_s'][::10],
            cameras=pack['cameras'], rooms=pack['rooms'], group=pack['group'])
