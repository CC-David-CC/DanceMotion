"""Open realized wrist truth only after saving all independent frame searches."""
from pathlib import Path
import hashlib
import json
import numpy as np

import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--direct",action="store_true")
parser.add_argument("--cotracker",action="store_true")
parser.add_argument("--cotracker25",action="store_true")
parser.add_argument("--merged",action="store_true")
args=parser.parse_args()
direct=args.direct
method="cotracker-merged" if args.merged else "cotracker25" if args.cotracker25 else "cotracker" if args.cotracker else "direct" if direct else "predictions"
here=Path(__file__).resolve().parent
scores={}
for take in json.loads((here/'protocol.json').read_text())['clips']:
    rig=json.loads((here.parents[2]/take/'cameras.json').read_text())
    motion=here.parents[7]/rig['trial']/'motion.npz'
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==rig['motion_sha256']
    xyz=np.load(motion)['positions_y_up'][:,21][:,[0,2,1]]*[1,-1,1]
    ext=np.array(rig['views']['front']['world_to_camera'])
    truth=(xyz@ext[:3,:3].T+ext[:3,3])*[1000,-1000,-1000]
    baseline=json.loads((here.parent/f'{take}-at_loss.json').read_text())
    losses={r['tick'] for r in baseline['observations'] if r['method']=='RGB optical flow' and r['xyz_front_camera_mm'] is None}
    path=here/f'{take}-{method}.json'
    rows=json.loads(path.read_text())['rows']
    def measure(rows):
        errors=[float(np.linalg.norm(np.array(row['candidates'][0]['xyz_mm'])-truth[row['tick']])/10) for row in rows if row['accepted']]
        return dict(tested=len(rows),reported=len(errors),within_10cm=sum(err<=10 for err in errors),errors_cm=errors)
    subset=measure([r for r in rows if r['tick'] in losses])
    scores[take]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),interruptions=sorted(losses),
                      at_loss=subset,all_post_anchor=measure(rows),passes=bool(subset['reported'] and
                      subset['reported']>=len(losses)*.5 and subset['within_10cm']>=.9*subset['reported']))
    scores[take]['without_pair']=sum(not row['candidates'] for row in rows)
    scores[take]['ambiguous_pair']=sum(bool(row['candidates']) and not row['accepted'] for row in rows)
(here/('scores.json' if method=='predictions' else f'{method}-scores.json')).write_text(json.dumps(scores,indent=2)+'\n')
print(json.dumps(scores,indent=2))
