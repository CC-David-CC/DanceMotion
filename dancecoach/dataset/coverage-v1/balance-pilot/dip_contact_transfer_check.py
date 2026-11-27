"""Score generated children against the preceding motor trials on the saved camera clock."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, calibrated_head, reference, sample


def compare(bank, parents, feedback):
    lineage = read(feedback/'lineage.json')
    request = read(bank/'request.json')
    assert digest(parents) == lineage['comparison_sha256']
    assert digest(feedback/'goals.npz') == request['family_reference_sha256'] == lineage['goals_sha256']
    candidates = set(read(bank/'screen.json')['candidates'])
    replay = read(bank/'model-replay.json')
    results = []
    for row in read(parents):
        if not row['fit_generated']:
            continue
        n = row['native']
        trial = HERE/n['trial']
        report = read(trial/'report.json')
        xml = Path(report['rig'])/'actuated_model.xml'
        assert digest(xml) == n['physics_sha256'] and digest(trial/'native-poses.npz') == n['native_trajectory_sha256']
        model = mj.MjModel.from_xml_path(str(xml))
        with np.load(trial/'trajectory.npz') as archive:
            times, actual = archive['time_s'], archive['actual']
        np.testing.assert_allclose(np.diff(times),.02,atol=1e-9)
        for clip in replay['rows']:
            src = bank/clip['clip']
            assert digest(src/'motion.npz') == clip['sha256']
            with np.load(src/'motion.npz') as raw:
                keys, goal = reference(model,raw['positions_y_up'],read(src/'generation.json')['fps'])
            goal[:,13] = calibrated_head(model,goal,report['head_calibration_chest_local'])
            goal[:,:,2] += report['installation_vertical_shift_m']
            error = 1000*np.linalg.norm(actual-sample(keys,goal,times),axis=2)
            k,j = np.unravel_index(error.argmax(),error.shape)
            results.append(dict(source=str(src.relative_to(HERE)),source_sha256=clip['sha256'],build=n['build'],
                                source_pass=str(src.relative_to(HERE)) in candidates,
                                generation_feedback=n['build'] not in lineage['excluded_builds'],
                                previous_native_sha256=n['native_trajectory_sha256'],camera_states=len(times),
                                peak_mm=float(error[k,j]),joint=BODIES[j],time_s=float(times[k])))
    (bank/'previous-executions-50hz.json').write_text(json.dumps(results,indent=2)+'\n')
    print([(r['build'],r['source'].split('/')[-1],r['source_pass'],round(r['peak_mm'],2)) for r in results])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bank','parents','feedback'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    compare(a.bank.resolve(),a.parents,a.feedback)
