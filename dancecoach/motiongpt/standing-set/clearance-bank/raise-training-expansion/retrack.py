"""Re-test distinct on-prompt targets with the shared chest-relative controller."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from raise_labels import measure

results = []
for row in json.loads((here/'results.json').read_text()):
    if row['duplicate_of'] or row['target']['sides'] != [row['side']] or row['qualified']:
        continue
    folder = here/f"raise-training-{row['seed']}"
    audit = folder/'chest-controller-floor.npz'
    if not audit.exists():
        with (folder/'chest-controller.log').open('w') as log:
            subprocess.run([sys.executable, here.parents[2]/'track_arms.py', '--standing-target',folder/'motion.npz',
                            '--standing-controller', '--standing-skill','raise-'+row['side'],'--capture-hz','50',
                            '--arm-gravity','--reach-aware-ankles','--reach-aware-lean','--quadratic-lean-taper',
                            '--arm-velocity','0.125','--lateral-damping','675','--audit-floor-loads',audit],check=True,stdout=log)
    trajectory = folder/'chest-controller-replay.npz'
    with np.load(audit) as data:
        assert np.allclose(np.diff(data['sample_time_s']),.02)
        np.savez_compressed(trajectory,positions_y_up=data['positions_y_up'],time_s=data['sample_time_s'])
        observed = measure(data['positions_y_up'],50)
        loads = data['floor_normal_N']
        supported = (loads[:,:2].sum(1)>0) & (loads[:,2]==0)
    qualified = observed['sides']==[row['side']] and supported.all()
    results.append(dict(**{k:row[k] for k in ('seed','side','prompt','sha256')},
                        trajectory=str(trajectory.relative_to(here)),realized=observed,
                        steps=len(loads),unsupported_steps=int((~supported).sum()),qualified=bool(qualified)))
(here/'retracked.json').write_text(json.dumps(results,indent=2)+'\n')
print(results)
