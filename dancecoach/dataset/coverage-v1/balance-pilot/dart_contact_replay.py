"""Compare motor plans on identical joint trajectories and the original native admission gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import mujoco as mj
import numpy as np

from contact_inverse import plan_forces
from dart_physics import HERE, audit, run


def replay(row, method):
    parent=HERE/row['trial']
    out=parent.parents[2]/(parent.parents[1].name+'-'+method)/parent.parent.name/row['build']
    src=HERE/row['source']
    record=json.loads((parent/'report.json').read_text())
    rig=Path(record['rig'])
    model=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    with np.load(parent/'plan.npz') as plan:
        keys=plan['qpos']
        initial_ctrl=plan['initial_ctrl']
        original={key:plan[key] for key in ('torque_nm','normal_N','unsupported_root','acceleration','velocity','solver_status')}
    fps=json.loads((src/'generation.json').read_text())['fps']
    if method=='native-pressure':
        from dart_pressure_forces import plan
        solution=plan(model,keys,original)
    else:
        solution=plan_forces(model,keys,np.arange(len(keys))/fps,None,initial_ctrl,minimize_shear=True)
    if np.any(solution['solver_status']):
        raise ValueError(f'Contact force planning failed for {parent}')
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'plan.npz',qpos=keys,initial_ctrl=initial_ctrl,**solution)
    run(rig,src,out,True,False,False,False,False,True,motion_contacts=True,
        moving_start=(keys[0],initial_ctrl,record['installation_vertical_shift_m'],record['loaded_start_transition_s']),
        prepared_qpos=keys,planned_torques=solution['torque_nm'],head_calibration=record['head_calibration_chest_local'])
    result=audit(src,rig,out)
    result.update(parent_trial=row['trial'],joint_plan_sha256=sha256(keys.tobytes()).hexdigest(),
                  kinematic_peak_cm=json.loads((out/'report.json').read_text())['fit']['peak_cm'],
                  unsupported_root_ticks=int((np.linalg.norm(solution['unsupported_root'],axis=1)>.01).sum()))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment',type=Path)
    parser.add_argument('method',choices=['min-shear','native-pressure'])
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(partial(replay,method=args.method),json.loads(args.experiment.read_text())))
    dest=args.experiment.with_stem(args.experiment.stem+'-'+args.method)
    dest.write_text(json.dumps(rows,indent=2)+'\n')
