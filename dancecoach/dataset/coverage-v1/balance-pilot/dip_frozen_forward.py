"""Replay the same measured motor commands against a newly generated, registered forward lift."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from dip_direction_physics import measure_direction
from dip_guided_balance import read
from equilibrium_stance import installed_commands
from omni_alignment import HERE, run
from omni_replay_guides import digest
from verify_support_transfer import audit


def execute(parent, source, protocol):
    native = parent['native']
    previous = HERE / native['trial']
    report = read(previous / 'report.json')
    rig = Path(report['rig'])
    assert digest(rig / 'actuated_model.xml') == native['physics_sha256']
    assert digest(previous / 'plan.npz') == native['plan_sha256']
    assert digest(previous / 'native-poses.npz') == native['native_trajectory_sha256']
    assert parent['direction_pass'] and native['action_pass']
    destination = source.parents[1] / 'frozen-trials' / native['build'] / source.name
    destination.mkdir(parents=True, exist_ok=True)
    copyfile(previous / 'plan.npz', destination / 'plan.npz')
    with np.load(destination / 'plan.npz') as plan:
        poses = plan['qpos']
        start = (poses[0], installed_commands(previous, plan), report['installation_vertical_shift_m'],
                 report['loaded_start_transition_s'])
        run(rig, source, destination, True, False, False, False, False, True, motion_contacts=True,
            head_calibration=report['head_calibration_chest_local'], moving_start=start,
            prepared_qpos=poses, planned_torques=plan['torque_nm'])
    check = dict(rig_sha256=native['physics_sha256'], source_sha256=digest(source/'motion.npz'),
                 plan_sha256=native['plan_sha256'])
    (destination/'check.json').write_text(json.dumps(check, indent=2)+'\n')
    with np.load(previous/'native-poses.npz') as a, np.load(destination/'native-poses.npz') as b:
        np.testing.assert_array_equal(a['time_s'], b['time_s'])
        np.testing.assert_array_equal(a['qpos'], b['qpos'])
    row = dict(build=native['build'], parent_trial=native['trial'], parent_native_sha256=native['native_trajectory_sha256'],
               source=str(source.relative_to(HERE)), planner='frozen motor commands', native=audit(destination), **check)
    measure_direction(row, 'forward', rig, protocol)
    (destination/'direction-decision.json').write_text(json.dumps(row, indent=2)+'\n')
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank', type=Path)
    parser.add_argument('parents', type=Path)
    parser.add_argument('protocol', type=Path)
    args = parser.parse_args()
    selection = read(args.bank/'three-rig-selection.json')
    assert selection['parents_sha256'] == digest(args.parents) and selection['protocol_sha256'] == digest(args.protocol)
    selected = selection['selected']
    source = HERE/selected['source']
    assert selected['qualifies'] and selected['source_sha256'] == digest(source/'motion.npz')
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(partial(execute, source=source, protocol=read(args.protocol)), read(args.parents)))
    (args.bank/'physics').mkdir(exist_ok=True)
    (args.bank/'physics/frozen-motors.json').write_text(json.dumps(rows, indent=2)+'\n')
