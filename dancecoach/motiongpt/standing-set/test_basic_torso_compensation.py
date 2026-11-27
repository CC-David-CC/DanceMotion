"""Run a common 50% torso correction at fixed actuator gains on the qualified basic suite."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from run_standing_suite import measure
from body_size import baseline_equivalent_pose

audit=json.loads((here/'basic-wrist-height-decomposition.json').read_text())['rows']


def evaluate(item):
    source,trial,load_scaled,sections,reach_taper=item
    scale,arm=trial['scale'],trial['arm_ratio']
    clip=here/source['clip']
    suffix=f'-arm-gravity-body{scale}-arm{arm}-scaled-gains-reach-aware-ankles'
    results={}
    variants=[('original',0.,'',[]),('half',.5,'-torso-comp0.5',[])]
    if load_scaled:
        variants.append(('load_scaled',.5,'-torso-comp0.5-load-scaled',['--load-scaled-compensation']))
    if sections:
        variants.append(('sections',.5,'-torso-comp0.5-load-scaled-sections',
                         ['--load-scaled-compensation','--sole-section-compensation']))
    if reach_taper:
        variants.append(('reach_taper',.5,'-torso-comp0.5-load-scaled-sections-reach-taper',
                         ['--load-scaled-compensation','--sole-section-compensation','--reach-aware-compensation']))
    for label,fraction,variant,flags in variants:
        directory=clip/('standing-controller-50hz-d450'+variant+suffix)
        if not all((directory/f).is_file() for f in ('motion.npz','report.json')):
            directory.mkdir(exist_ok=True)
            with (directory/'run.log').open('w') as log:
                subprocess.run([sys.executable,here.parent/'track_arms.py','--standing-controller','--standing-target',clip/'motion.npz',
                    '--capture-hz','50','--lateral-damping','450','--arm-gravity','--body-scale',str(scale),'--arm-ratio',str(arm),
                    '--size-aware-gains','--reach-aware-ankles','--torso-compensation',str(fraction)]+flags,stdout=log,stderr=subprocess.STDOUT,check=True)
        report=json.loads((directory/'report.json').read_text())
        assert report['target_sha256']==source['source_sha256'] and report['rig_sha256']==trial['rig_sha256']
        with np.load(directory/'motion.npz') as f:
            p,t,loads=(f[k] for k in ('positions_y_up','time_s','ground_normal_N_left_right_other'))
        action=measure(source['skill'],baseline_equivalent_pose(p,scale,arm))
        supported=(loads[:,:2].sum(axis=1)>0)&(loads[:,2]==0)
        sides={}
        fractions={}
        for i,side in enumerate(('left','right')):
            row=next(r for r in audit if (r['source'],r['scale'],r['side'])==(source['clip'],scale,side))
            idx=int(np.argmin(abs(t-row['time_at_generated_peak_s'])))
            height=100*(p[idx,20+i,1]-p[idx,16+i,1])
            sides[side]=float(height)
            if label in ('load_scaled','sections','reach_taper'):
                assert len(report['torso_compensation_at_capture'])==len(t)
                fractions[side]=report['torso_compensation_at_capture'][idx]
        results[label]=dict(heights_cm_at_source_peak=sides,qualified=bool(supported.all() and action['action_pass'] and action['in_place']),
                            sole_supported_frames=int(supported.sum()),frames=len(t),action=action,
                            mean_wrist_error_arm_lengths=report['reach']['mean_wrist_error_arm_lengths'])
        if fractions:
            results[label]['compensation_fraction_at_peak']=fractions
    return dict(skill=source['skill'],scale=scale,**results)


if __name__=='__main__':
    suite=json.loads((here/'basic-suite-audit-reach-aware-ankles.json').read_text())
    parser=argparse.ArgumentParser()
    parser.add_argument('--load-scaled',action='store_true')
    parser.add_argument('--sections',action='store_true')
    parser.add_argument('--reach-taper',action='store_true')
    args=parser.parse_args()
    jobs=[(s,t,args.load_scaled or args.sections or args.reach_taper,args.sections or args.reach_taper,args.reach_taper) for s in suite if s['qualified'] for t in s['trials']]
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(evaluate,jobs))
    (here/('basic-reach-taper-compensation.json' if args.reach_taper else 'basic-sole-section-compensation.json' if args.sections else 'basic-load-scaled-compensation.json' if args.load_scaled else 'basic-torso-compensation.json')).write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:
        candidate=r['reach_taper' if args.reach_taper else 'sections' if args.sections else 'load_scaled' if args.load_scaled else 'half']
        print(r['skill'],r['scale'],candidate['qualified'],candidate['heights_cm_at_source_peak'])
