"""Refit every directional start that failed a joint limit at the first native instant."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from dip_guided_balance import read
from dip_physics import qualified_start
from equilibrium_stance import replay
from omni_alignment import HERE
from omni_replay_guides import digest


def qualify(job):
    folder,row = job
    control = HERE/row['trial']
    assert digest(control/'native-poses.npz')==row['native_sha256']
    case = folder/'start-matrix'/row['direction']/row['build']/Path(row['source']).name
    case.mkdir(parents=True,exist_ok=True)
    level = case/'level'
    if not level.exists():
        level.symlink_to(control.parent/'level',target_is_directory=True)
    assert level.resolve()==control.parent/'level'
    static = replay(level/'report.json',True,False,limit_ball_angles=True)
    p = case/'loaded-equilibrium'
    assert static['checked_native_states']==1+static['steps']==20001
    passed = qualified_start(static)
    result = dict(source=row['source'],build=row['build'],direction=row['direction'],control_violation=row['first_violation'],
                  input_trajectory_sha256=digest(level/'trajectory.npz'),native_sha256=digest(p/'native-poses.npz'),
                  fit_sha256=digest(p/'static-fit.npz'),trial=str(p.relative_to(HERE)),qualified=passed,static=static)
    (case/'start-decision.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder.resolve()
    study=folder/'joint-results.json'
    rows=[r for r in read(study)['rows'] if r.get('first_violation') and r['first_violation']['reason']=='joint_limit'
          and r['first_violation']['time_s']==0.]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(qualify,[(folder,row) for row in rows]))
    output=dict(original_matrix_sha256=digest(study),passed=sum(r['qualified'] for r in results),rows=results)
    (folder/'start-matrix-results.json').write_text(json.dumps(output,indent=2)+'\n')
    print(output['passed'],len(results))
