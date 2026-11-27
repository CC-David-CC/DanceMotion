"""Test a small swing-ankle pitch change as the returning heel approaches the floor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from dip_takeoff_clearance import smooth
from omni_alignment import HERE, run
from omni_replay_guides import digest
from verify_support_transfer import audit


def landing(job):
    n,angle=job
    trial=HERE/n['trial']
    report=read(trial/'report.json')
    rig,source=Path(report['rig']),Path(report['source'])
    for file,key in [(trial/'plan.npz','plan_sha256'),(rig/'actuated_model.xml','physics_sha256'),
                     (trial/'native-poses.npz','native_trajectory_sha256'),(source/'motion.npz','original_sha256')]:
        assert digest(file)==n[key]
    swing={'right-stance':'left','left-stance':'right'}[source.parent.name]
    model=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    ankle=model.joint('joint_'+swing+'_ankle')
    assert abs(ankle.axis[0])>.99 and n['action_pass']
    with np.load(trial/'plan.npz') as old:
        t,q,torque,initial=[old[key] for key in ('time_s','qpos','torque_nm','initial_ctrl')]
    end=n['upright_clear_hold_s'][1]
    # The end of measured clearance precedes impact. Taper out during double support.
    envelope=smooth((t-end+.10)/.20)*(1-smooth((t-end-.43)/.35))
    idx=int(ankle.qposadr[0])
    dq=angle*ankle.axis[0]*envelope
    q[:,idx]+=dq
    assert q[:,idx].min()>=ankle.range[0] and q[:,idx].max()<=ankle.range[1]
    out=trial.with_name(trial.name+f'-landing{angle:g}')
    out.mkdir(exist_ok=True)
    from contact_inverse import plan_forces
    estimate=plan_forces(model,q,t,source.parent.name.split('-')[0],initial)
    np.savez_compressed(out/'plan.npz',time_s=t,qpos=q,torque_nm=torque,initial_ctrl=initial,
                        landing_delta_rad=dq,unsupported_root=estimate['unsupported_root'])
    run(rig,source,out,True,False,False,False,False,True,motion_contacts=True,
        head_calibration=report['head_calibration_chest_local'],prepared_qpos=q,planned_torques=torque,
        moving_start=(q[0],initial,report['installation_vertical_shift_m'],report['loaded_start_transition_s']))
    check=dict(rig_sha256=n['physics_sha256'],source_sha256=n['original_sha256'],plan_sha256=digest(out/'plan.npz'))
    (out/'check.json').write_text(json.dumps(check,indent=2)+'\n')
    return dict(build=n['build'],native=audit(out),fit_generated=True,parent_trial=n['trial'],
                parent_native_sha256=n['native_trajectory_sha256'],end_clearance_s=end,ankle_delta_rad=angle)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    p.add_argument('--clip',required=True)
    p.add_argument('--angle',type=float,default=-.012)
    a=p.parse_args()
    if not -.03<=a.angle<0:
        p.error('Swing ankle change must be in [-0.03,0) radians')
    rows=[r['native'] for r in read(a.comparison) if Path(r['native']['source']).name==a.clip]
    assert len(rows)==3 and len({r['build'] for r in rows})==3
    with ProcessPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(landing,[(r,a.angle) for r in rows]))
    dest=a.comparison.with_name(f'{a.clip}-landing{a.angle:g}.json')
    dest.write_text(json.dumps(results,indent=2)+'\n')
    print([(r['build'],r['native']['max_floor_indentation_mm'],r['native']['max_source_error_cm']) for r in results])
