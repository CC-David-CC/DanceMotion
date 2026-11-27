"""Compare the two-wave controller and its baseline across five skills and two builds."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from body_size import baseline_equivalent_pose
from run_standing_suite import measure

root=Path(__file__).resolve().parent
suite=root/'standing-set'
sources={'stand':suite/'candidates/stand-261125410','raise-left':suite/'raise-left',
         'raise-right':suite/'raise-right','open-arms':suite/'candidates/open-arms-261125650',
         'right-wave':root/'right-wave'}
builds={'longer thighs':(.9,1.05,1.1,1.),'longer torso':(1.1,.95,1.,1.1)}

def trial(spec, *, world_arm_targets=False, arm_velocity=False, arm_preview_ms=0):
    skill,folder,build,damping,lean,arm_gain,torso_comp,pitch_only=spec
    scale,arm,thigh,torso=builds[build]
    arm_suffix='' if arm_gain==1 else f'-arms{arm_gain:g}x'
    comp_suffix=f'-torso-comp{torso_comp:g}' if torso_comp else ''
    if pitch_only: comp_suffix+='-pitch'
    frame_suffix='-world' if world_arm_targets else ''
    velocity_suffix='-arm-velocity' if arm_velocity else ''
    if arm_velocity and arm_velocity!=1:
        velocity_suffix+=str(float(arm_velocity))
    if arm_preview_ms:
        velocity_suffix+=f'-preview{arm_preview_ms}ms'
    path=folder/(f'standing-controller-50hz-d{damping}{frame_suffix}{comp_suffix}{arm_suffix}{velocity_suffix}-arm-gravity-body{scale}-arm{arm}'
                 f'-thigh{thigh}-shin1.0-torso{torso}-scaled-gains-reach-aware-ankles')
    if lean: path=path.with_name(path.name+'-'+lean)
    source=folder/'motion.npz'
    if not (path/'report.json').exists():
        subprocess.run([sys.executable,str(root/'track_arms.py'),'--standing-target',str(source),
                        '--standing-controller',*(['--world-arm-targets'] if world_arm_targets else []),'--capture-hz','50','--arm-gravity','--reach-aware-ankles',
                        '--size-aware-gains','--arm-preview-ms',str(arm_preview_ms),*(['--arm-velocity',str(float(arm_velocity))] if arm_velocity else []),'--torso-compensation',str(torso_comp),*(['--pitch-only-compensation'] if pitch_only else []),'--arm-gain-scale',str(arm_gain),'--lateral-damping',str(damping),'--body-scale',str(scale),
                        '--arm-ratio',str(arm),'--thigh-ratio',str(thigh),'--torso-ratio',str(torso)]+({'forward-lean':['--forward-balance-lean'],'support-lean':['--support-lean'],'reach-aware-lean':['--reach-aware-lean'],'quadratic-lean':['--reach-aware-lean','--quadratic-lean-taper']}.get(lean,[])),check=True)
    report=json.loads((path/'report.json').read_text())
    assert report['target_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    assert report['rig_sha256']==hashlib.sha256((path/'actuated_model.xml').read_bytes()).hexdigest()
    assert report.get('arm_preview_ms',0)==arm_preview_ms
    if 'arm_velocity_feedforward' in report:
        assert report['arm_velocity_feedforward']==bool(arm_velocity)
    assert report.get('arm_velocity_fraction',float(bool(arm_velocity)))==arm_velocity
    assert report.get('pitch_only_compensation',False)==pitch_only
    assert report.get('torso_compensation_fraction',0)==torso_comp
    assert report.get('arm_position_gain_scale',1.)==arm_gain
    assert report['lateral_damping_Ns_per_m']==damping
    assert report['capture_hz']==50 and 'source_bilateral_outward_gain_arm_lengths' in report
    with np.load(source) as archive: target=measure(skill,archive['positions_y_up'])
    assert target['in_place'] and target['action_pass']
    with np.load(path/'motion.npz') as archive:
        times=archive['time_s']
        np.testing.assert_allclose(np.diff(times),.02)
        loads=archive['ground_normal_N_left_right_other']
        support=(loads[:,:2].sum(axis=1)>0)&(loads[:,2]==0)
        action=measure(skill,baseline_equivalent_pose(archive['positions_y_up'],scale,arm))
    row=dict(skill=skill,build=build,damping=damping,trial=str(path.relative_to(root)),
             source_sha256=report['target_sha256'],rig_sha256=report['rig_sha256'],
             frames=len(times),sole_only_frames=int(support.sum()),first_support_failure_s=None if support.all()
             else round(float(times[np.flatnonzero(~support)[0]]),3),movement=action,
             mean_wrist_error_arm_lengths=report['reach']['mean_wrist_error_arm_lengths'],
             passed=bool(support.all() and action['action_pass'] and action['in_place']))
    print(skill,build,damping,row['passed'],flush=True)
    return row

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=int,help='Evaluate a single damping setting in a separate report.')
    parser.add_argument('--bank-transfer',action='store_true',help='Use the previously identified distinct bank trajectories.')
    lean=parser.add_mutually_exclusive_group()
    lean.add_argument('--forward-balance-lean',dest='lean',action='store_const',const='forward-lean')
    lean.add_argument('--support-lean',dest='lean',action='store_const',const='support-lean')
    lean.add_argument('--reach-aware-lean',dest='lean',action='store_const',const='reach-aware-lean')
    lean.add_argument('--quadratic-lean-taper',dest='lean',action='store_const',const='quadratic-lean')
    parser.add_argument('--pitch-only-compensation',action='store_true')
    parser.add_argument('--torso-compensation',type=float,default=0.)
    parser.add_argument('--arm-gain-scale',type=float,default=1.)
    parser.add_argument('--distinct-candidates',action='store_true',help='Score every other distinct candidate trajectory passing the existing source screens.')
    args=parser.parse_args()
    candidate=args.candidate
    if args.bank_transfer:
        if candidate is None: parser.error('Specify a candidate for transfer evaluation')
        bank=json.loads((suite/'frozen-bank-01/scores.json').read_text())
        sources={r['skill']:suite/r['clip'] for r in bank if r['new_trajectory']}
    settings=(candidate,) if candidate is not None else (450,700)
    clips=list(sources.items())
    if args.distinct_candidates:
        if args.bank_transfer or candidate is None: parser.error('Use one candidate setting for the distinct-candidate evaluation')
        def fingerprint(path):
            with np.load(path/'motion.npz') as archive:
                pose=archive['positions_y_up']
            return hashlib.sha256(np.ascontiguousarray(pose,dtype='<f8').tobytes()).hexdigest()
        seen={fingerprint(p) for p in [*sources.values(),*(p.parent for p in (suite/'frozen-bank-01').glob('*/generation.json'))]}
        clips=[]
        for file in sorted((suite/'candidates').glob('*/motion.npz')):
            skill=file.parent.name.rsplit('-',1)[0]
            if skill not in sources: continue
            digest=fingerprint(file.parent)
            with np.load(file) as archive: screen=measure(skill,archive['positions_y_up'])
            if digest not in seen and screen['action_pass'] and screen['in_place']:
                clips.append((skill,file.parent))
                seen.add(digest)
    jobs=[(skill,folder,build,damping,args.lean,args.arm_gain_scale,args.torso_compensation,args.pitch_only_compensation) for skill,folder in clips for build in builds for damping in settings]
    with ThreadPoolExecutor(max_workers=4) as pool: rows=list(pool.map(trial,jobs))
    output=root.parent/'site/6/proportioned-basics.json'
    if candidate is not None: output=output.with_stem(output.stem+f'-d{candidate}')
    if args.bank_transfer: output=output.with_stem(output.stem+'-transfer')
    if args.distinct_candidates: output=output.with_stem(output.stem+'-distinct')
    if args.lean: output=output.with_stem(output.stem+'-'+args.lean)
    if args.arm_gain_scale!=1.: output=output.with_stem(output.stem+f'-arms{args.arm_gain_scale:g}x')
    if args.torso_compensation: output=output.with_stem(output.stem+f'-torso-comp{args.torso_compensation:g}')
    if args.pitch_only_compensation: output=output.with_stem(output.stem+'-pitch')
    output.write_text(json.dumps(dict(controller_sha256=hashlib.sha256((root/'track_arms.py').read_bytes()).hexdigest(),
        scope=('Additional distinct source-qualified archive motions.' if args.distinct_candidates else 'Distinct archived bank trajectories.' if args.bank_transfer else 'Five development motions.')+
              ' 50 Hz samples. Movement screens use baseline-equivalent pose.',
        sources=[dict(skill=s,path=str(p.relative_to(root))) for s,p in clips] if args.distinct_candidates else {s:str(p.relative_to(root)) for s,p in clips},trials=rows),indent=2)+'\n')
