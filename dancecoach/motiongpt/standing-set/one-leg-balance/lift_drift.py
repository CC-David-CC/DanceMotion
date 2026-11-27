"""Inspect pelvis orientation at the boundaries of the measured clearance intervals."""
import json
import mujoco as mj
import numpy as np
from score import here, digest

records = []
for row in json.loads((here/'level-flat-hips-brake-center-gated-results.json').read_text()):
    stance = row['stance']
    record = row['physics']
    folder = here.parents[1]/record['trial']
    xml = folder/'actuated_model.xml'
    assert digest(xml) == record['rig_sha256']
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    pelvis = model.body('body_pelvis').id
    ankle = model.body(f'body_{stance}_ankle').id
    phases = {'gate':row['gate']['opened_s']}
    phases['first_clear'], phases['last_clear'] = record['stance'][stance]['qualified_hold']['interval_s']
    metrics = {}
    with np.load(folder/'motion.npz') as a:
        for label, time in phases.items():
            i = np.searchsorted(a['time_s'],time)
            data.qpos[:] = a['realized_qpos'][i]
            mj.mj_fwdPosition(model,data)
            up = data.xmat[pelvis].reshape(3,3)[:,2]
            offset = data.subtree_com[pelvis]-data.xpos[ankle]
            metrics[label] = dict(time_s=float(a['time_s'][i]),pelvis_tilt_deg=float(np.degrees(np.arccos(np.clip(up[2],-1.,1.)))),
                                  com_x_from_stance_ankle_m=float(offset[0]),com_forward_from_stance_ankle_m=float(offset[1]))
    records.append(dict(stance=stance,scale=row['scale'],samples=metrics))
(here/'roll-ankle-drift.json').write_text(json.dumps(records,indent=2)+'\n')
