"""Compare two existing source-aware pressure planners on the selected directional targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from dip_compare_planner import compare
from dip_direction_physics import measure_direction
from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest


def run_case(job):
    old, pelvis, protocol = job
    source = HERE / old['source']
    rig = Path(read(HERE / old['native']['trial'] / 'report.json')['rig'])
    assert digest(rig/'actuated_model.xml') == old['rig_sha256']
    assert digest(source/'motion.npz') == old['source_sha256']
    try:
        result = compare((source.parents[1],old,pelvis))
    except np.linalg.LinAlgError as exc:
        result = dict(build=old['build'],source=old['source'],source_sha256=old['source_sha256'],
                      rig_sha256=old['rig_sha256'],rejection=str(exc))
    result['follow_pelvis'] = pelvis
    measure_direction(result,old['direction'],rig,protocol)
    result['control_direction_pass'] = old['direction_pass']
    return result


def main(folder):
    folder = folder.resolve()
    selected = read(folder/'selected-tracking.json')
    old = read(folder/'direction-physics.json')
    protocol = read(folder/'protocol.json')
    assert old['screen_sha256'] == digest(folder/'direction-screens.json')
    keys = {(r['source'],r['build']):r['native_sha256'] for r in selected}
    cases = [r for r in old['rows'] if (r['source'],r['build']) in keys]
    assert len(cases) == len(keys) == 6
    assert all(keys[r['source'],r['build']]==r['native']['native_trajectory_sha256'] for r in cases)
    jobs = [(r,pelvis,protocol) for r in cases for pelvis in (False,True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_case,jobs))
    out = dict(selection_sha256=digest(folder/'selected-tracking.json'),control_sha256=digest(folder/'direction-physics.json'),
               protocol_sha256=digest(folder/'protocol.json'),results=results)
    (folder/'source-planner-results.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Admissions',sum(r['admitted'] for r in results),'of',len(results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder)
