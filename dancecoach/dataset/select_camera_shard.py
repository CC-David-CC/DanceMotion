"""Select planned cameras farthest from completed views in normalized design space."""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('bank', type=Path)
parser.add_argument('--completed', type=Path, nargs='+', required=True, help='Existing capture.json files from this bank')
parser.add_argument('--count', type=int, required=True)
args = parser.parse_args()
rows = [json.loads(line) for line in args.bank.read_text().splitlines()]
lookup = {r['id']:i for i,r in enumerate(rows)}
used = set()
for path in args.completed:
    capture = json.loads(path.read_text())
    i = lookup[capture['camera_id']]
    if capture['design'] != rows[i] or not capture['samples']:
        raise ValueError(f"Mismatched or empty capture: {path}")
    used.add(i)
if not 0 < args.count <= len(rows)-len(used):
    parser.error("Count exceeds remaining bank size or is nonpositive")

def features(r):
    angle = np.radians(r['azimuth_deg'])
    elevation = np.arctan2(r['target_height_m']-r['camera_height_m'],r['horizontal_radius_m'])
    return [r['camera_height_m'],r['ceiling_clearance_m'],r['horizontal_fov_deg'],
            r['horizontal_radius_m'],elevation,np.cos(angle),np.sin(angle),float(r['path']=='orbit')]

x = np.array([features(r) for r in rows])
scale = np.ptp(x,axis=0)
x /= np.where(scale>0,scale,1)
nearest = np.full(len(rows),np.inf)
def include(i):
    np.minimum(nearest,np.square(x-x[i]).sum(axis=1),out=nearest)
for i in sorted(used):
    include(i)
selected = []
for _ in range(args.count):
    nearest[list(used)] = -np.inf
    i = int(nearest.argmax())
    selected.append(rows[i]['id'])
    used.add(i)
    include(i)
print(' '.join(selected))
