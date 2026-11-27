"""Recompute standing error at every native instant from archived states and the installed target."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from dip_physics import qualified_start
from equilibrium_stance import native_hold_check
from omni_alignment import HERE
from omni_replay_guides import digest


def recheck(row):
    folder = HERE/row['trial']
    assert digest(folder/'native-poses.npz')==row['native_sha256']
    assert digest(folder/'static-fit.npz')==row['fit_sha256']
    model = mj.MjModel.from_xml_path(str(Path(read(folder/'report.json')['rig'])/'actuated_model.xml'))
    with np.load(folder/'static-fit.npz') as z:
        target = z['target_m']
    violation,stats = native_hold_check(model,folder,target)
    old = row['static']
    assert violation==old['first_pose_violation'] and stats['checked_native_states']==old['checked_native_states']
    assert stats['native_peak_cm'] >= old['sim_peak_cm']-1e-9
    return dict(trial=row['trial'],native_sha256=row['native_sha256'],fit_sha256=row['fit_sha256'],
                **stats,qualified=qualified_start({**old,**stats}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix',type=Path)
    path=parser.parse_args().matrix
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(recheck,read(path)['rows']))
    result=dict(matrix_sha256=digest(path),rows=rows,passed=sum(r['qualified'] for r in rows),
                peak_mm=10*max(r['native_peak_cm'] for r in rows))
    path.with_name('start-native-recheck.json').write_text(json.dumps(result,indent=2)+'\n')
    print(len(rows),result['passed'],result['peak_mm'])
