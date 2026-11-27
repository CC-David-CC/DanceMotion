"""Audit generated source and both realized sizes under one fixed controller configuration."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from body_size import baseline_equivalent_pose
from run_standing_suite import SKILLS, measure

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--ankle-feedback-scale',type=float,default=1.)
parser.add_argument('--reach-aware-ankles',action='store_true')
parser.add_argument('--bank',type=Path,help='Score the exact task list from this preregistered directory.')
args = parser.parse_args()
scale_gain = args.ankle_feedback_scale
suffix = '' if scale_gain==1 else f'-ankle-feedback{scale_gain:g}'
if args.reach_aware_ankles:
    suffix = '-reach-aware-ankles'
suite = Path(__file__).resolve().parent/'standing-set'
sources = sorted(suite.glob('candidates/*/generation.json'))
sources.extend(p for p in suite.glob('*/generation.json') if p.parent.name in SKILLS)
if args.bank:
    bank = args.bank.resolve()
    protocol = json.loads((bank/'protocol.json').read_text())
    sources = [bank/f"{t['skill']}-{t['seed']}"/'generation.json' for t in protocol['tasks']]
    seen = set(protocol['prior_trajectory_hashes'])
    assert args.reach_aware_ankles
report = []
for path in sources:
    folder = path.parent
    skill = next((s for s in SKILLS if folder.name == s or folder.name.startswith(s+'-')),None)
    if skill is None:
        continue
    generation = json.loads(path.read_text())
    native = folder/'motion.npz'
    source_hash = hashlib.sha256(native.read_bytes()).hexdigest()
    pose = np.load(native)['positions_y_up']
    source = measure(skill,pose)
    row = dict(skill=skill,clip=str(folder.relative_to(suite)),seed=generation['seed'],
               source_sha256=source_hash,source=source,controller_variant=suffix or "baseline",trials=[])
    if args.bank:
        trajectory = np.ascontiguousarray(pose,dtype='<f8')
        header = json.dumps([generation['fps'],list(trajectory.shape)],separators=(',',':'))
        digest = hashlib.sha256(header.encode()+b'\n'+trajectory.tobytes()).hexdigest()
        row.update(trajectory_sha256=digest,new_trajectory=digest not in seen)
        seen.add(digest)
    for scale,arms in [(.9,1.05),(1.1,.95)]:
        trial = folder/f'standing-controller-50hz-d450-arm-gravity-body{scale}-arm{arms}-scaled-gains{suffix}'
        if not (trial/'report.json').exists():
            if args.bank:
                raise FileNotFoundError(trial/'report.json')
            continue
        provenance = json.loads((trial/'report.json').read_text())
        if args.reach_aware_ankles:
            assert 'source_bilateral_outward_gain_arm_lengths' in provenance
        else:
            assert provenance.get('ankle_feedback_scale',1.)==scale_gain
        assert provenance['target_sha256']==source_hash and provenance['capture_hz']==50
        with np.load(trial/'motion.npz') as motion:
            assert np.allclose(np.diff(motion['time_s']),.02)
            action = measure(skill,baseline_equivalent_pose(motion['positions_y_up'],scale,arms))
            loads = motion['ground_normal_N_left_right_other']
        support = bool(((loads[:,:2].sum(1)>0) & (loads[:,2]==0)).all())
        row['trials'].append(dict(scale=scale,arm_ratio=arms,frames=len(loads),ankle_multiplier=provenance.get("ankle_feedback_scale",1.),rig_sha256=provenance['rig_sha256'],
                                  sole_only_support=support,action=action,passed=support and action['in_place'] and action['action_pass']))
    row['qualified']=bool(source['in_place'] and source['action_pass'] and len(row['trials'])==2 and
                          all(t['passed'] for t in row['trials']))
    report.append(row)
destination = bank/'scores.json' if args.bank else suite/f'basic-suite-audit{suffix}.json'
destination.write_text(json.dumps(report,indent=2)+'\n')
for row in report:
    if row['qualified']:
        print(row['skill'],row['clip'])
