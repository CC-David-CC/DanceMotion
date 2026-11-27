"""Compare two fixed controller configurations on distinct source-qualified bank raises."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np

from score_com_basics import evaluate as com_trial
from score_proportioned_basics import root, suite, builds, trial
from run_standing_suite import measure

bank=suite/'clearance-bank'
site=root.parent/'site/6'
seen={}

def fingerprint(folder):
    with np.load(folder/'motion.npz') as f:
        return hashlib.sha256(np.ascontiguousarray(f['positions_y_up'],dtype='<f8').tobytes()).hexdigest()

for stem in ('','-transfer','-distinct'):
    record=json.loads((site/f'proportioned-basics-d675{stem}-quadratic-lean.json').read_text())
    for row in record['trials']:
        folder=(root/row['trial']).parent
        seen[fingerprint(folder)]=str(folder.relative_to(root))

screen=[]
jobs=[]
for directory,prefix in [(bank,'clearance'),(bank/'reserved-raises','reserved')]:
    for item in json.loads((directory/'protocol.json').read_text()):
        folder=directory/f"{prefix}-{item['seed']}"
        digest=fingerprint(folder)
        skill='raise-'+item['side']
        with np.load(folder/'motion.npz') as f: source=measure(skill,f['positions_y_up'])
        prior=seen.get(digest)
        eligible=prior is None and source['in_place'] and source['action_pass']
        screen.append(dict(seed=item['seed'],requested=skill,prior=prior,digest=digest,source=source,eligible=eligible))
        if eligible:
            seen[digest]=str(folder.relative_to(root))
            jobs.extend((skill,folder,build) for build in builds)

def compare(job):
    skill,folder,build=job
    first=trial((skill,folder,build,675,'quadratic-lean',1.,0.,False))
    second=com_trial((skill,folder,build,True))
    assert first['rig_sha256']==second['rig_sha256'] and first['source_sha256']==second['source_sha256']
    report=json.loads((root/second['trajectory']).with_name('report.json').read_text())
    second['mean_wrist_error_arm_lengths']=report['reach']['mean_wrist_error_arm_lengths']
    return dict(source=folder.name,build=build,quadratic=first,com=second)

with ThreadPoolExecutor(3) as pool:
    pairs=list(pool.map(compare,jobs))
(bank/'raise-controller-transfer.json').write_text(json.dumps(dict(screen=screen,pairs=pairs),indent=2)+'\n')
