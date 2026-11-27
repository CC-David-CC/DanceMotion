"""Independently reproduce admitted replays and join their impulse and work checks to camera exposures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from dart_camera_loads import pack
from dart_impulse_check import replay
from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest


def check(row, *, contact_valid_trial=False):
    n=row['native']
    folder=HERE/n['trial']
    if contact_valid_trial:
        assert row['direction_pass'] and n['action_pass'] and n['first_pose_violation'] is None
        assert max(n['max_floor_indentation_mm'],n['max_body_overlap_mm'])<=1 and n['sole_only_steps']==n['steps']
    else:
        assert n['original_pass']
    assert digest(folder/'native-poses.npz')==n['native_trajectory_sha256']
    source=HERE/n['source']/'motion.npz'
    assert digest(source)==n['original_sha256']
    dest=folder/'balance-audit'
    rig=Path(read(folder/'report.json')['rig'])
    dt=float(ET.parse(rig/'actuated_model.xml').find('option').get('timestep'))
    replay(folder,dt,dest)
    file=dest/f'{dt*1e6:g}us.json'
    result=read(file)
    assert result['reproduced_original_native_poses_and_loads'] and result['steps']==n['steps']
    with np.load(folder/'trajectory.npz') as z:
        both=int((z['load_N'][:,:2].min(axis=1)>0).sum())
    intervals=pack(dict(trial=n['trial'],source_sha256=n['original_sha256'],native_audit=str(file.relative_to(HERE)),both_loaded=both))
    def ratio(key):
        return result[key]['sum_step_residual_norm']/result[key]['sum_external_impulse_norm']
    return dict(build=n['build'],source=n['source'],trial=n['trial'],native_sha256=n['native_trajectory_sha256'],
                native_audit=str(file.relative_to(HERE)),audit_sha256=digest(file),camera_intervals=intervals,
                relative_linear_impulse_residual=ratio('linear_Ns'),relative_angular_impulse_residual=ratio('angular_about_world_origin_Nms'),
                peak_running_work_energy_difference_J=result['work_J']['max_cumulative_residual'],
                absolute_work_J=result['work_J']['absolute_work_sum'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    a=p.parse_args()
    rows=[r for r in read(a.comparison) if r['native']['original_pass']]
    with ProcessPoolExecutor(max_workers=3) as pool:
        evidence=list(pool.map(check,rows))
    a.comparison.with_stem(a.comparison.stem+'-budgets').write_text(json.dumps(evidence,indent=2)+'\n')
    print([(r['build'],r['relative_linear_impulse_residual']) for r in evidence])
