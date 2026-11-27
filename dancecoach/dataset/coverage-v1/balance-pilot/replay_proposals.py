"""Replay two unedited proposals and test one previously qualified adapted target across rigs."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from screen import HERE, BALANCE
from score import digest, replay

OUTPUT=BALANCE/'proposal-transfer-261134'
OPTIONS=['--standing-controller','--capture-hz','50','--arm-gravity','--track-weight-shift',
         '--lateral-damping','450','--center-over-shoe','--hip-transfer','--anticipate-landing',
         '--bilateral-landing','--landing-transfer','--swing-pitch','--stance-pressure',
         '--level-shoes','--brake-transfer','--trial-rig',str(BALANCE/'flat-roll-ankles.xml')]
PROFILES={'legacy-baseline':[], 'mri-baseline':['--mass-profile','adult-mri']}
for build in ('small','large'):
    trial=json.loads((HERE.parent/'lower-body-trials/knee-bend'/build/'report.json').read_text())
    rig=json.loads((Path(trial['rig'])/'report.json').read_text())
    PROFILES['mri-'+build]=['--mass-profile','adult-mri','--size-aware-gains']
    for param in ('body_scale','arm_ratio','arm_radius_ratio','thigh_ratio','shin_ratio','torso_ratio'):
        PROFILES['mri-'+build].extend(['--'+param.replace('_','-'),str(rig[param])])


def run(job):
    source,side,kind,build=job
    dest=OUTPUT/(source.name+'-'+build)
    dest.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source/'motion.npz',dest/'motion.npz')
    command=[sys.executable,str(BALANCE.parents[1]/'track_arms.py'),*OPTIONS,'--load-gated-lift',side,
             '--standing-target',str(dest/'motion.npz'),*PROFILES[build]]
    with (dest/'controller.log').open('w') as log:
        subprocess.run(command,check=True,stdout=log,stderr=log,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'))
    path,=dest.glob('standing-controller*/report.json')
    report=json.loads(path.read_text())
    assert report['target_sha256']==digest(source/'motion.npz')
    return dict(source=str(source.relative_to(HERE.parents[2])),kind=kind,stance=side,build=build,
                target_sha256=report['target_sha256'],gate=report['lift_gate'],physics=replay(path.parent))


def main():
    screen=json.loads((HERE/'source-screen.json').read_text())
    jobs=[]
    for p in screen['replay_sources']:
        source=HERE/p
        jobs.append((source,source.parent.name.split('-')[0],'generated','legacy-baseline'))
    for build in PROFILES:
        jobs.append((BALANCE/'prompted-transfer-control/right-constrained','right','adapted',build))
    with ThreadPoolExecutor(3) as pool:
        results=list(pool.map(run,jobs))
    (HERE/'physics-check.json').write_text(json.dumps(results,indent=2)+'\n')
    for r in results:
        s=r['physics']['stance'][r['stance']]
        print(r['kind'],r['stance'],r['build'],s['qualified_hold']['duration_s'],s['physics_pass'])


if __name__=='__main__':
    main()
