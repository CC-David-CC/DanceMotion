"""Test a 3 ms integrator against a qualified 0.5 ms replay on shared native timestamps."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from dart_impulse_check import BalanceAudit, summarize
from dart_physics import BODIES, HERE, run
from omni_replay_guides import digest


def evaluate():
    trial = (HERE / 'dart-basic-65-sweep-left' / 'double-support-whole-body-arm-detail-smooth1-arm-start0.65-native-pressure'
             / 'raise-left' / 'mri-large')
    fine = trial / 'impulse-check/500us/native'
    out = trial / 'three-ms-study'
    out.mkdir(exist_ok=True)
    read = lambda p: json.loads(p.read_text())
    report = read(trial / 'report.json')
    rig = Path(report['rig'])
    tree = ET.parse(rig / 'actuated_model.xml')
    tree.find('option').set('timestep', '0.003')
    tree.write(out / 'actuated_model.xml')
    (out / 'report.json').write_bytes((rig / 'report.json').read_bytes())
    assert digest(trial / 'plan.npz') == digest(fine / 'plan.npz')
    with np.load(trial / 'plan.npz') as f:
        q, ctrl, torque = f['qpos'], f['initial_ctrl'], f['torque_nm']
    audit = BalanceAudit(q[0])
    run(out, Path(report['source']), out / 'native', True, False, False, False, False, True,
        motion_contacts=True, moving_start=(q[0], ctrl, report['installation_vertical_shift_m'], report['loaded_start_transition_s']),
        prepared_qpos=q, planned_torques=torque, head_calibration=report['head_calibration_chest_local'], step_observer=audit)
    steps, states, budget = summarize(audit, .003)
    np.savez_compressed(out / 'budget.npz', states=states, steps=steps)
    (out / 'budget.json').write_text(json.dumps(budget, indent=2)+'\n')
    m = mj.MjModel.from_xml_path(str(out / 'actuated_model.xml'))
    d = mj.MjData(m)
    ids = [m.body('body_'+name).id for name in BODIES]
    def landmarks(folder, stride):
        with np.load(folder / 'native-poses.npz') as f:
            pose, t = f['qpos'][::stride], f['time_s'][::stride]
        result = []
        for p in pose:
            d.qpos[:] = p
            mj.mj_kinematics(m, d)
            result.append(d.xpos[ids].copy())
        return t, np.array(result)
    t, xyz = landmarks(out / 'native', 20)
    tf, xf = landmarks(fine, 120)
    np.testing.assert_allclose(t, tf, atol=1e-10, rtol=0)
    with np.load(fine / 'trajectory.npz') as f:
        np.testing.assert_allclose(t, f['time_s'][::3], atol=1e-10, rtol=0)
        target = f['generated'][::3]
        fine_loads = f['load_N'][:,:2]
    coarse_loads = steps[:,9:11]
    records = dict(original_trial=str(trial.relative_to(HERE)), plan_sha256=digest(trial/'plan.npz'),
        source_sha256=digest(Path(report['source'])/'motion.npz'), original_xml_sha256=digest(rig/'actuated_model.xml'),
        seconds=float(t[-1]), comparison_interval_s=.06, shared_timestamps=len(t),
        coarse_timestep_ms=3, fine_timestep_ms=.5, steps=len(steps),
        either_shoe_unloaded_ticks=int((coarse_loads.min(axis=1)==0).sum()),
        fine_either_shoe_unloaded_ticks=int((fine_loads.min(axis=1)==0).sum()),
        peak_change_from_fine_mm=float(1000*np.linalg.norm(xyz-xf, axis=2).max()),
        peak_generated_joint_error_at_shared_times_mm=float(1000*np.linalg.norm(xyz-target, axis=2).max()),
        fine_peak_generated_joint_error_at_shared_times_mm=float(1000*np.linalg.norm(xf-target, axis=2).max()),
        energy_work_residual_peak_J=budget['work_J']['max_cumulative_residual'],
        absolute_work_J=budget['work_J']['absolute_work_sum'])
    (out/'comparison.json').write_text(json.dumps(records,indent=2)+'\n')
    print(records)


if __name__ == '__main__':
    evaluate()
