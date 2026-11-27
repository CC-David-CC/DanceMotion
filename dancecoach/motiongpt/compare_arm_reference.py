"""Cross the arm command reference frame on the fixed quadratic-lean controller."""
from concurrent.futures import ThreadPoolExecutor
import json

from score_proportioned_basics import builds, root, sources, suite, trial

bank=suite/'clearance-bank'
transfer=json.loads((bank/'raise-controller-transfer.json').read_text())
jobs=[('development',skill,folder,build) for skill,folder in sources.items() for build in builds]
for row in transfer['pairs']:
    baseline=row['quadratic']
    jobs.append(('transfer',baseline['skill'],(root/baseline['trial']).parent,row['build']))

def compare(job):
    group,skill,folder,build=job
    config=(skill,folder,build,675,'quadratic-lean',1.,0.,False)
    chest=trial(config)
    world=trial(config,world_arm_targets=True)
    assert chest['source_sha256']==world['source_sha256'] and chest['rig_sha256']==world['rig_sha256']
    return dict(group=group,source=str(folder.relative_to(root)),skill=skill,build=build,chest=chest,world=world)

with ThreadPoolExecutor(4) as pool:
    rows=list(pool.map(compare,jobs))
(bank/'arm-reference-results.json').write_text(json.dumps(rows,indent=2)+'\n')
