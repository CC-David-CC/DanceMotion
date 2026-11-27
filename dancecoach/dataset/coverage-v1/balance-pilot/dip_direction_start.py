"""Test a legal ball-joint installation on the same two directional development clips."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from contact_inverse import MissingTerminalEquilibrium, replay as actuate
from dip_direction_physics import measure_direction
from dip_guided_balance import read
from equilibrium_stance import replay as install
from omni_alignment import HERE
from omni_replay_guides import digest
from support_transfer import MissingSupportPolygon, replay as prepare
from verify_support_transfer import MODE, audit


def run_case(job):
    row, folder, protocol = job
    control = HERE/row['native']['trial']
    assert digest(control/'native-poses.npz') == row['native']['native_trajectory_sha256']
    info = read(control/'report.json')
    rig = Path(info['rig'])
    source = HERE/row['source']
    assert digest(rig/'actuated_model.xml') == row['rig_sha256']
    assert digest(source/'motion.npz') == row['source_sha256']
    case = folder/'bounded-start'/row['direction']/row['build']/source.name
    case.mkdir(parents=True,exist_ok=True)
    level = case/'level'
    if not level.exists():
        level.symlink_to(control.parent/'level',target_is_directory=True)
    assert level.resolve() == control.parent/'level'
    result = dict(source=row['source'],build=row['build'],rig_sha256=row['rig_sha256'],
                  source_sha256=row['source_sha256'],control=row['native'],control_direction_pass=row['direction_pass'])
    try:
        result['installation'] = install(level/'report.json',True,False,limit_ball_angles=True)
        static = case/'loaded-equilibrium'
        result['installation_sha256'] = digest(static/'static-fit.npz')
        prepare(static/'report.json',True,True,True)
        actuate(case/'pressure-transfer',True,True,1.5,True,True,False,False,terminal_effort=True)
        result['native'] = audit(case/(MODE+'-terminal-effort'))
        assert result['native']['native_states'] == row['native']['native_states']
    except (MissingSupportPolygon,MissingTerminalEquilibrium,np.linalg.LinAlgError) as error:
        result['rejection'] = str(error)
    measure_direction(result,row['direction'],rig,protocol)
    (case/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder = parser.parse_args().folder.resolve()
    selected = read(folder/'selected-tracking.json')
    keys = {(r['source'],r['build']):r['native_sha256'] for r in selected}
    rows = [r for r in read(folder/'direction-physics.json')['rows'] if (r['source'],r['build']) in keys]
    assert len(rows) == len(keys) == 6
    assert all(keys[r['source'],r['build']]==r['native']['native_trajectory_sha256'] for r in rows)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_case,[(r,folder,read(folder/'protocol.json')) for r in rows]))
    out=dict(selection_sha256=digest(folder/'selected-tracking.json'),results=results)
    (folder/'bounded-start-results.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Admissions',sum(r['admitted'] for r in results),'of',len(results))
