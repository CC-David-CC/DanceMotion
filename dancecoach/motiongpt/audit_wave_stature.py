"""Cross stature and limb proportions on two generated two-wave targets."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json

from audit_com_support import audit
from compare_step_damping import flags
from score_proportioned_basics import builds, sources, suite, trial


def score(job):
    folder, build, velocity = job
    row = trial(('right-wave', folder, build, 675, 'quadratic-lean', 1., 0., False), arm_velocity=velocity)
    step = audit(dict(row, trajectory=row['trial']+'/motion.npz', realized=row['movement'],
                      sole_support_all=row['sole_only_frames']==row['frames']), flags + (['--arm-velocity',str(velocity)] if velocity else []))
    return dict(target=folder.name, arm_velocity_fraction=velocity, stature_and_proportions=builds[build],
                sampled=row, integration=step)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm-velocity',nargs='?',const=1.,default=0.,type=float)
    velocity=parser.parse_args().arm_velocity
    if not 0 <= velocity <= 1:
        parser.error('--arm-velocity must be between zero and one')
    builds.update({'shorter with longer torso':(.9,.95,1.,1.1),
                   'taller with longer thighs':(1.1,1.05,1.1,1.)})
    clips=[sources['right-wave'], suite/'frozen-bank-01/right-wave-261125714']
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(score,[(clip,build,velocity) for clip in clips for build in builds]))
    assert len({r['sampled']['source_sha256'] for r in rows})==2
    name='wave-stature-cross'
    if velocity:
        baseline=json.loads((suite/(name+'.json')).read_text())
        controls={(r['target'],r['sampled']['build']):r for r in baseline}
        for row in rows:
            sample=row['sampled']
            control=controls[row['target'],sample['build']]
            for key in ('rig_sha256','source_sha256','frames'):
                assert sample[key]==control['sampled'][key]
            row['control_trial']=control['sampled']['trial']
            row['right_wrist_error_change_arm_lengths']=(sample['mean_wrist_error_arm_lengths'][1]
                - control['sampled']['mean_wrist_error_arm_lengths'][1])
        name+='-arm-velocity' + (str(velocity) if velocity!=1 else '')
    (suite/(name+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
