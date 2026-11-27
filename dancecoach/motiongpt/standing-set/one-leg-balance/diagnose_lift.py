"""Locate the first change in shoe support after the lift gate using retained 50 Hz samples."""
import json

import mujoco as mj
import numpy as np

from score import here, rig


def diagnose(row):
    folder = here.parents[1]/row['physics']['trial']
    stance = int(row['stance']=='right')
    with np.load(folder/'motion.npz') as data:
        t, loads, pose = (data[k] for k in ('time_s','ground_normal_N_left_right_other','positions_y_up'))
        poses = data['realized_qpos']
    opened = row['gate']['opened_s']
    gate_frame = np.searchsorted(t, opened)
    xml = folder/'actuated_model.xml'
    model = mj.MjModel.from_xml_path(str(xml if xml.exists() else rig))
    d = mj.MjData(model)
    d.qpos[:] = poses[gate_frame]
    mj.mj_forward(model, d)
    floor = model.geom('floor').id
    prefix = 'sole_'+row['stance']+'_'
    contacts = [c.pos[0] for c in d.contact if floor in c.geom
                and any(model.geom(g).name.startswith(prefix) for g in c.geom)]
    com = d.subtree_com[model.body('body_pelvis').id,0]
    gate_geometry = dict(sample_s=float(t[gate_frame]), com_x_m=float(com),
                         stance_contact_x_range_m=[float(min(contacts)),float(max(contacts))],
                         com_outside_stance_lateral_range_m=float(max(0.,min(contacts)-com,com-max(contacts))))

    change = np.flatnonzero((t >= opened) & ((loads[:,:2]<=0).any(axis=1) | (loads[:,2]>0)))
    if not len(change):
        return dict(first_support_change=None)
    i = change[0]
    return dict(gate_geometry=gate_geometry, first_support_change_s=float(t[i]), seconds_after_gate=float(t[i]-opened),
                stance_load_N=float(loads[i,stance]), swing_load_N=float(loads[i,1-stance]),
                other_load_N=float(loads[i,2]),
                pelvis_from_stance_ankle_x_m=float(pose[i,0,0]-pose[i,7+stance,0]),
                pelvis_from_stance_ankle_forward_m=float(pose[i,7+stance,2]-pose[i,0,2]))


if __name__ == '__main__':
    rows = json.loads((here/'load-gated-results.json').read_text())
    report = [dict(stance=r['stance'], scale=r['scale'], **diagnose(r)) for r in rows]
    (here/'load-gated-first-contact-change.json').write_text(json.dumps(report,indent=2)+'\n')
