"""Repeat the selected refined forward lift with a higher-power worst-landmark standing fit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from contact_inverse import MissingTerminalEquilibrium,replay as actuate
from dip_direction_physics import measure_direction
from dip_guided_balance import read
from dip_physics import qualified_start
from equilibrium_stance import replay as install
from omni_alignment import HERE
from omni_replay_guides import digest
from support_transfer import MissingSupportPolygon,replay as prepare
from verify_support_transfer import MODE,audit


def evaluate(job):
    old,protocol=job
    src=HERE/old['source']
    assert digest(src/'motion.npz')==old['source_sha256']
    bank=src.parents[1]
    control=bank/'fresh-checked-trials'/old['build']/src.name
    assert digest(control/'loaded-equilibrium/native-poses.npz')==old['start_native_sha256']
    out=bank/'peak-start'/old['build']/src.name
    out.mkdir(parents=True,exist_ok=True)
    level=out/'level'
    if not level.exists():
        level.symlink_to(control/'level',target_is_directory=True)
    assert level.resolve()==control/'level'
    rig=Path(read(level/'report.json')['rig'])
    assert digest(rig/'actuated_model.xml')==old['rig_sha256']
    start=install(level/'report.json',True,False,limit_ball_angles=True,minimize_peak=True)
    r=dict(source=old['source'],source_sha256=old['source_sha256'],build=old['build'],rig_sha256=old['rig_sha256'],
           qualified_start=qualified_start(start),loaded_start=start,
           start_native_sha256=digest(out/'loaded-equilibrium/native-poses.npz'),previous_start_native_sha256=old['start_native_sha256'])
    if r['qualified_start']:
        try:
            prepare(out/'loaded-equilibrium/report.json',True,True,True)
            actuate(out/'pressure-transfer',True,True,1.5,True,True,False,False,terminal_effort=True)
            r['native']=audit(out/(MODE+'-terminal-effort'))
        except (MissingTerminalEquilibrium,MissingSupportPolygon,np.linalg.LinAlgError) as exc:
            r['rejection']=str(exc)
    else:
        r['rejection']='Starting pose failed the standing checks'
    measure_direction(r,'forward',rig,protocol)
    (out/'direction-decision.json').write_text(json.dumps(r,indent=2)+'\n')
    return r


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('bank',type=Path)
    args=parser.parse_args()
    comparison=args.bank/'forward-feedback-check.json'
    old=[r for r in read(comparison)['rows'] if r['planner']=='fresh']
    assert len(old)==3
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(evaluate,[(r,read(args.folder/'protocol.json')) for r in old]))
    (args.bank/'peak-start-results.json').write_text(json.dumps(dict(comparison_sha256=digest(comparison),rows=rows),indent=2)+'\n')
