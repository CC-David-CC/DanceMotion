"""Index existing realized raise trajectories and group controller variants by native source."""
import hashlib
import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
base=here.parent
groups={}
for report in sorted(base.rglob('standing-controller*/report.json')):
    folder=report.parent.parent
    if not folder.name.startswith(('raise-left','raise-right')) or not (folder/'motion.npz').exists():
        continue
    config=json.loads(report.read_text())
    if config.get('capture_hz')!=50:
        continue
    with np.load(folder/'motion.npz') as f:
        sha=hashlib.sha256(f['positions_y_up'].tobytes()).hexdigest()
    with np.load(report.with_name('motion.npz')) as f:
        pose=f['positions_y_up']
        height=pose[:,20:22,1]-pose[:,16:18,1]
        load=f['ground_normal_N_left_right_other']
        group=groups.setdefault(sha,dict(aliases=[],runs=[]))
        alias=str(folder.relative_to(base))
        if alias not in group['aliases']:
            group['aliases'].append(alias)
        group['runs'].append(dict(path=str(report.parent.relative_to(base)),ticks=len(pose),
            above=(height>0).sum(axis=0).tolist(),peak_m=height.max(axis=0).tolist(),
            stature=config.get('body_scale',1),minimum_root_height_m=config['root_height_min_m'],
            feet_loaded_fraction=float((load[:,:2].sum(axis=1)>0).mean())))
(here/'archive.json').write_text(json.dumps(groups,indent=2)+'\n')
print(len(groups),'distinct sources',sum(len(v['runs']) for v in groups.values()),'runs')
