"""Score the already-frozen landmark estimates against the native right wrist."""
import argparse
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--captures',type=Path,default=here)
folder=parser.parse_args().captures
summary={}
for take in ('right912small','wave914small'):
    rig=json.loads((folder/take/'cameras.json').read_text())
    xyz=np.load(here.parents[6]/rig['trial']/'motion.npz')['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
    rows=json.loads((folder/take/'marker-estimates.json').read_text())
    out={}
    for key in ('named','assisted','color'):
        errors=np.array([100*np.linalg.norm(r[key]-xyz[r['tick']]) for r in rows if r[key] is not None])
        out[key]=dict(samples=len(rows),reported=len(errors),within_10cm=int(sum(errors<=10)),
                      mean_cm=float(errors.mean()) if len(errors) else None)
    summary[take]=out
(folder/'marker-scores.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
