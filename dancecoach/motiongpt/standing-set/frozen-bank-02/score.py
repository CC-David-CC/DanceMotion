"""Score the registered prompts and both realized trajectories independently."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

bank=Path(__file__).resolve().parent
sys.path.insert(0,str(bank.parents[1]))
from body_size import baseline_equivalent_pose
from run_standing_suite import measure

protocol=json.loads((bank/'protocol.json').read_text())
for file,digest in protocol['files'].items():
    assert hashlib.sha256((bank.parents[3]/file).read_bytes()).hexdigest()==digest
seen=set(protocol['prior_trajectory_hashes'])
rows=[]
for task in protocol['tasks']:
    skill=task['skill']
    folder=bank/f"{skill}-{task['seed']}"
    native=folder/'motion.npz'
    generated=json.loads((folder/'generation.json').read_text())
    assert all(task[k]==generated[k] for k in ('prompt','seed'))
    with np.load(native) as arrays:
        pose=np.ascontiguousarray(arrays['positions_y_up'],dtype='<f8')
    assert pose.shape==(generated['frames'],22,3) and np.isfinite(pose).all()
    header=json.dumps([generated['fps'],list(pose.shape)],separators=(',',':'))
    digest=hashlib.sha256(header.encode()+b'\n'+pose.tobytes()).hexdigest()
    row=dict(**task,clip=folder.name,trajectory_sha256=digest,new_trajectory=digest not in seen,
             source_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),source=measure(skill,pose),trials=[])
    seen.add(digest)
    for scale,arms,thigh,torso in protocol['rigs']:
        [run]=folder.glob(f'standing-controller-*body{scale}-*-quadratic-lean')
        report=json.loads((run/'report.json').read_text())
        assert report['target_sha256']==row['source_sha256'] and report['arm_position_gain_scale']==1
        assert report['torso_compensation_fraction']==0 and report['lateral_damping_Ns_per_m']==675
        assert [report[k] for k in ('body_scale','arm_ratio','thigh_ratio','torso_ratio')]==[scale,arms,thigh,torso]
        with np.load(run/'motion.npz') as a:
            np.testing.assert_allclose(np.diff(a['time_s']),.02)
            xyz=a['positions_y_up']
            loads=a['ground_normal_N_left_right_other']
            action=measure(skill,baseline_equivalent_pose(xyz,scale,arms))
            supported=(loads[:,:2].sum(1)>0)&(loads[:,2]==0)
        row['trials'].append(dict(scale=scale,arm_ratio=arms,run=run.name,frames=len(loads),
                             sole_only_frames=int(supported.sum()),action=action,
                             wrist_error_arm_lengths=report['reach']['mean_wrist_error_arm_lengths'],
                             passed=bool(supported.all() and action['action_pass'] and action['in_place'])))
    row['qualified']=row['source']['action_pass'] and row['source']['in_place'] and all(t['passed'] for t in row['trials'])
    rows.append(row)
    print(skill,row['new_trajectory'],row['source'],[t['passed'] for t in row['trials']])
(bank/'scores.json').write_text(json.dumps(rows,indent=2)+'\n')
