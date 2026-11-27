"""Repeat the powered comparisons with sideways shoe rotation permitted during flight."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from contact_inverse import MissingTerminalEquilibrium, replay as actuate
from dip_direction_physics import measure_direction
from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from support_transfer import MissingSupportPolygon, replay as prepare
from verify_support_transfer import MODE, audit


def run(job, *, swing_target=None):
    control,protocol=job
    previous=HERE/control['native']['trial']
    base=previous.parent
    static=base/'loaded-equilibrium'
    info=read(static/'report.json')
    rig=Path(info['rig'])
    assert digest(static/'native-poses.npz')==control['start_native_sha256']
    assert digest(rig/'actuated_model.xml')==control['rig_sha256']
    src=HERE/control['source']
    assert digest(src/'motion.npz')==control['source_sha256']
    row={k:control[k] for k in ('source','build','source_sha256','rig_sha256','start_native_sha256','qualified_start')}
    row['control_native_sha256']=control['native']['native_trajectory_sha256']
    plan_name='pressure-transfer-'+(swing_target or 'swing-roll')
    try:
        prepare(static/'report.json',True,True,True,swing_roll=swing_target is None,swing_target=swing_target)
        actuate(base/plan_name,True,True,1.5,True,True,False,False,terminal_effort=True)
        trial=base/(MODE.replace('pressure-transfer',plan_name)+'-terminal-effort')
        n=audit(trial)
        with np.load(trial/'plan.npz') as z:
            if swing_target:
                row['swing_target']=swing_target
            else:
                row['peak_planned_swing_roll_deg']=float(np.rad2deg(np.abs(z['swing_roll_rad'])).max())
        assert n['original_sha256']==control['source_sha256'] and n['native_states']==control['native']['native_states']
        row['native']=n
    except (MissingSupportPolygon,MissingTerminalEquilibrium,np.linalg.LinAlgError) as error:
        row['rejection']=str(error)
    measure_direction(row,control['direction'],rig,protocol)
    return row


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder.resolve()
    selected={r['updated'] for r in read(folder/'comparison-inputs.json')['selected']}
    control=folder/'comparison-results.json'
    protocol=read(folder/'protocol.json')
    cases=[(r,protocol) for r in read(control)['rows'] if r['source'] in selected and r.get('native')]
    with ProcessPoolExecutor(max_workers=min(3,len(cases))) as pool:
        results=list(pool.map(run,cases))
    (folder/'swing-roll-results.json').write_text(json.dumps(dict(control_sha256=digest(control),rows=results),indent=2)+'\n')
