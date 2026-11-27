"""Score the fixed COM ankle controller on five standing skills and two proportioned builds."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import subprocess
import sys

import numpy as np
from body_size import baseline_equivalent_pose
from run_standing_suite import measure
from score_proportioned_basics import builds, root, sources


def evaluate(job, velocity=False, fore_aft=False):
    skill,folder,build,com = job
    scale,arm,thigh,torso=builds[build]
    source=folder/'motion.npz'
    arm_mode='-arm-velocity' if velocity else ''
    balance_mode='-fore-aft' if fore_aft else ''
    name=(f'standing-controller-50hz-d450-world-arms2x{balance_mode}{arm_mode}-body{scale}-arm{arm}'
          f'-thigh{thigh}-shin1.0-torso{torso}-scaled-gains')
    if com:
        name+='-com-ankles'
    out=folder/name
    if not (out/'report.json').exists() or not (out/'motion.npz').exists():
        out.mkdir(exist_ok=True)
        with (out/'run.log').open('w') as log:
            subprocess.run([sys.executable,root/'track_arms.py','--standing-controller',
                            '--standing-target',source,'--capture-hz','50','--world-arm-targets','--stiffer-arms',
                            '--lateral-damping','450','--size-aware-gains','--body-scale',str(scale),'--arm-ratio',str(arm),
                            '--thigh-ratio',str(thigh),'--torso-ratio',str(torso)]+(['--com-ankles'] if com else [])+(['--arm-velocity'] if velocity else [])+(['--fore-aft-balance'] if fore_aft else []),
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    r=json.loads((out/'report.json').read_text())
    assert r['target_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    assert r['rig_sha256']==hashlib.sha256((out/'actuated_model.xml').read_bytes()).hexdigest()
    with np.load(source) as d:
        request=measure(skill,d['positions_y_up'])
        assert request['action_pass'] and request['in_place']
    with np.load(out/'motion.npz') as d:
        times=d['time_s']
        np.testing.assert_allclose(np.diff(times),.02)
        loads=d['ground_normal_N_left_right_other']
        supported=(loads[:,:2].sum(1)>0)&(loads[:,2]==0)
        action=measure(skill,baseline_equivalent_pose(d['positions_y_up'],scale,arm))
    row=dict(skill=skill,build=build,com_ankles=com,arm_velocity=velocity,fore_aft_balance=fore_aft,source_sha256=r['target_sha256'],rig_sha256=r['rig_sha256'],
             trajectory=str((out/'motion.npz').relative_to(root)),ticks=len(times),target=request,realized=action,
             sole_support_all=bool(supported.all()),first_support_failure_s=None if supported.all() else float(times[~supported][0]),
             mean_wrist_error_arm_lengths=r['reach']['mean_wrist_error_arm_lengths'],
             max_toe_excursion_m=r['peak_toe_horizontal_displacement_from_first_sample_m'],
             passed=bool(supported.all() and action['action_pass'] and action['in_place']))
    print(skill,build,com,row['sole_support_all'],action['action_pass'],action['in_place'],flush=True)
    return row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--compare-fore-aft',action='store_true',
                       help='Compare loaded-contact fore-aft feedback with COM ankles and arm velocity fixed.')
    group.add_argument('--compare-arm-velocity', action='store_true',
                        help='Keep COM ankles enabled and compare arm velocity feedforward on/off.')
    args=parser.parse_args()
    if args.compare_fore_aft:
        modes=[(True,True,False),(True,True,True)]
        filename='com-ankle-velocity-fore-aft.json'
    elif args.compare_arm_velocity:
        modes=[(True,False,False),(True,True,False)]
        filename='com-ankle-arm-velocity.json'
    else:
        modes=[(False,False,False),(True,False,False)]
        filename='com-ankle-basics.json'
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(evaluate,(s,f,b,c),v,fa) for s,f in sources.items() for b in builds for c,v,fa in modes]
        rows=[job.result() for job in jobs]
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        assert a['rig_sha256']==b['rig_sha256'] and a['source_sha256']==b['source_sha256']
    (root/'standing-set'/filename).write_text(json.dumps(rows,indent=2)+'\n')
