"""Check the anatomical clauses of typed standing prompts on their native clocks."""
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from dart_physics import BODIES,HERE

def source_instructions(row,action):
    with np.load(HERE/row['source']/'motion.npz') as f:
        p=f['positions_y_up']
    down=bool(np.all(p[:,20:22,1]<p[:,18:20,1]) and np.all(p[:,18:20,1]<p[:,16:18,1]))
    extra={}
    passed=row['source_pass']
    if action=='stand':
        extra['both_arms_down_throughout']=down
        passed &= down
    if action.startswith('raise-'):
        wrist=20+int(action=='raise-right')
        extra['peak_wrist_above_source_head_landmark_m']=float(np.max(p[:,wrist,1]-p[:,15,1]))
        passed &= extra['peak_wrist_above_source_head_landmark_m']>0
    return dict(source=row['source'],action_screen_pass=row['source_pass'],instruction_screen_pass=bool(passed),**extra)


def inspect_trial(row,action):
    if 'rejection' in row:
        return row
    trial=HERE/row['trial']
    report=json.loads((trial/'report.json').read_text())
    model=mj.MjModel.from_xml_path(str(Path(report['rig'])/'actuated_model.xml'))
    assert sha256((HERE/row['source']/'motion.npz').read_bytes()).hexdigest()==row['source_sha256']
    with np.load(trial/'plan.npz') as plan:
        checks=dict(plan_frames=len(plan['qpos']),plan_sha256=sha256(plan['qpos'].tobytes()).hexdigest())
        if 'native_pressure_used' in plan:
            checks['native_pressure_frames']=int(plan['native_pressure_used'].sum())
    prompt_pass=row['simulated_action']['action_pass'] and row['simulated_action']['in_place']
    # "Above your head" requires clearance over the rig's physical crown.
    if action.startswith('raise-') or action=='stand':
        d=mj.MjData(model)
        ids=[model.body('body_'+n).id for n in BODIES]
        head=model.geom('surface_head_volume')
        assert head.type[0]==mj.mjtGeom.mjGEOM_SPHERE
        with np.load(trial/'native-poses.npz') as states:
            height=[]
            crown=[]
            for pose in states['qpos']:
                d.qpos[:]=pose
                mj.mj_kinematics(model,d)
                height.append(d.xpos[ids,2].copy())
                crown.append(d.geom_xpos[head.id,2]+head.size[0])
        h=np.array(height)
        if action.startswith('raise-'):
            side=int(action=='raise-right')
            clearance=float((h[:,18+side]-crown).max())
            checks['peak_wrist_above_crown_m']=clearance
            prompt_pass &= clearance>0
        else:
            down=bool(np.all(h[:,18:20]<h[:,16:18]) and np.all(h[:,16:18]<h[:,14:16]))
            checks['both_arms_down_throughout']=down
            prompt_pass &= down
    return dict(**row,**checks,prompt_pass=bool(prompt_pass),double_support_admission=bool(
        row['qualified'] and row['both_shoes_loaded_steps']==row['steps'] and prompt_pass))
