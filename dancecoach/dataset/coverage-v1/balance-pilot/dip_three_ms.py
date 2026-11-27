"""Compare 3 ms single-support runs with verified 0.5 ms runs at every common native state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from dart_impulse_check import BalanceAudit, summarize
from dart_refined_capture import HERE, read, digest
from verify_support_transfer import audit, BODIES
from omni_alignment import run


def compare(row):
    n = row['native']
    fine = HERE/n['trial']
    assert digest(fine/'native-poses.npz') == n['native_trajectory_sha256']
    info = read(fine/'report.json')
    rig, src = Path(info['rig']), Path(info['source'])
    dt = .003
    xml = ET.parse(rig/'actuated_model.xml')
    assert float(xml.find('option').get('timestep')) == .0005
    xml.find('option').set('timestep',str(dt))
    out = fine.with_name(fine.name+'-3ms-study')
    model_folder = out/'rig'
    model_folder.mkdir(parents=True,exist_ok=True)
    model_file = model_folder/'actuated_model.xml'
    xml.write(model_file)
    shutil.copyfile(rig/'report.json',model_folder/'report.json')
    shutil.copyfile(fine/'plan.npz',out/'plan.npz')
    with np.load(out/'plan.npz') as z:
        track = BalanceAudit(z['qpos'][0])
        run(model_folder,src,out,True,False,False,False,False,True,motion_contacts=True,
            head_calibration=info['head_calibration_chest_local'],prepared_qpos=z['qpos'],planned_torques=z['torque_nm'],
            moving_start=(z['qpos'][0],z['initial_ctrl'],info['installation_vertical_shift_m'],info['loaded_start_transition_s']),
            step_observer=track)
    steps, states, budget = summarize(track,dt)
    np.savez_compressed(out/'budget.npz',steps=steps,states=states)
    (out/'budget.json').write_text(json.dumps(budget,indent=2)+'\n')
    check = dict(rig_sha256=digest(model_file),source_sha256=digest(src/'motion.npz'),plan_sha256=digest(out/'plan.npz'))
    assert (check['source_sha256'],check['plan_sha256']) == (n['original_sha256'],n['plan_sha256'])
    (out/'check.json').write_text(json.dumps(check,indent=2)+'\n')
    co = audit(out)
    model = mj.MjModel.from_xml_path(str(model_file))
    data = mj.MjData(model)
    ids = [model.body('body_'+name).id for name in BODIES]
    with np.load(out/'native-poses.npz') as a, np.load(fine/'native-poses.npz') as b:
        times = a['time_s']
        idx = np.rint(times/.0005).astype(int)
        np.testing.assert_allclose(times,b['time_s'][idx],atol=1e-11,rtol=0)
        worst = 0.
        for q,p in zip(a['qpos'],b['qpos'][idx],strict=True):
            data.qpos[:] = q
            mj.mj_kinematics(model,data)
            xyz = data.xpos[ids].copy()
            data.qpos[:] = p
            mj.mj_kinematics(model,data)
            worst = max(worst,float(np.linalg.norm(data.xpos[ids]-xyz,axis=1).max()))
    return dict(native=co,fine_native_sha256=n['native_trajectory_sha256'],shared_states=len(times),
                shared_end_s=float(times[-1]),peak_joint_change_mm=1000*worst,
                fine_peak_source_error_mm=10*n['max_source_error_cm'],energy_work_residual_peak_J=budget['work_J']['max_cumulative_residual'],
                relative_linear_residual=budget['linear_Ns']['sum_step_residual_norm']/budget['linear_Ns']['sum_external_impulse_norm'],
                relative_angular_residual=budget['angular_about_world_origin_Nms']['sum_step_residual_norm']/budget['angular_about_world_origin_Nms']['sum_external_impulse_norm'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fine',type=Path)
    parser.add_argument('--direction-protocol', type=Path, help='Recheck the prompted direction on the coarse trajectory')
    args = parser.parse_args()
    rows = [r for r in read(args.fine) if r['native']['original_pass']]
    with ProcessPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(compare,rows))
    if args.direction_protocol:
        from dip_direction_physics import measure_direction
        protocol = read(args.direction_protocol)
        for previous, coarse in zip(rows, result, strict=True):
            trial = HERE/coarse['native']['trial']
            rig = Path(read(trial/'report.json')['rig'])
            measure_direction(coarse, previous['direction'], rig, protocol)
            coarse['direction_protocol_sha256'] = digest(args.direction_protocol)
    args.fine.with_stem(args.fine.stem+'-3ms-study').write_text(json.dumps(result,indent=2)+'\n')
