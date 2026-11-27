"""Publish only T2M-GPT arm raises that passed on each of the three physical builds."""
import hashlib
import json
from pathlib import Path

import numpy as np

bank=Path(__file__).resolve().parent
repo=bank.parents[3]
rows=[]
for skill in ('raise-left','raise-right'):
    passed=[r for r in json.loads((bank/skill/'qualification.json').read_text()) if r['accepted']]
    for r in passed:
        assert set(r['trials'])=={'small','baseline','large'}
        src=bank/skill/str(r['seed'])
        with np.load(src/'motion.npz') as f:
            assert hashlib.sha256(f['positions_y_up'].tobytes()).hexdigest()==r['group']
        for build,trial in r['trials'].items():
            assert trial['passed'] and trial['peak_cm']<1 and not trial['pose_violations']
            assert trial['source_action']['action_pass'] and trial['source_action']['in_place']
            assert trial['motion']['action_pass'] and trial['motion']['in_place']
            folder=Path(trial['trial'])
            rows.append(dict(shard=f"t2m-{skill}-{r['seed']}-{build}",split='train',group=r['group'],skill=skill,
                             seed=r['seed'],prompt=r['prompt'],build=build,trial=str(folder.relative_to(repo)),
                             frames=trial['frames'],path_seed=81000+r['seed']%1000))
(bank/'capture.json').write_text(json.dumps(rows,indent=2)+'\n')
print('Qualified physical trials:',len(rows))
