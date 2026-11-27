"""Measure hip translation, shoe tilt and load when the center comes closest to support."""
import json
import numpy as np
import mujoco as mj
from score import digest, here, rig


def measure(row):
    folder = here.parents[1]/row['physics']['trial']
    xml = folder/'actuated_model.xml'
    if not xml.exists():
        xml = rig
    assert digest(xml) == row['physics']['rig_sha256']
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    stance = row['stance']
    side = int(stance == 'right')
    direction = 2*side-1
    ankle = model.body('body_'+stance+'_ankle').id
    hip = model.body('body_'+stance+'_hip').id
    pelvis = model.body('body_pelvis').id
    samples = json.loads((folder/'center.json').read_text())
    with np.load(folder/'motion.npz') as a:
        q, loads, t = a['realized_qpos'], a['ground_normal_N_left_right_other'], a['time_s']
    np.testing.assert_allclose(t,[s['time_s']+model.opt.timestep for s in samples],atol=1e-8)
    supported = (loads[:,:2]>0).all(axis=1) & (loads[:,2]==0)
    lost = np.flatnonzero(~supported)
    end = int(lost[0]) if len(lost) else len(samples)
    best = max((i for i in range(end) if samples[i]['margin_m'] is not None),
               key=lambda i:samples[i]['margin_m'])
    impacts = np.flatnonzero(loads[:,2] > 0)
    measurements = []
    for i in (0,best):
        data.qpos[:] = q[i]
        mj.mj_fwdPosition(model,data)
        # Tilt of the shoe's lateral axis above horizontal (world z up).
        tilt = np.degrees(np.arcsin(np.clip(data.xmat[ankle].reshape(3,3)[2,0],-1,1)))
        measurements.append(np.array([direction*(data.xpos[b,0]-data.xpos[ankle,0])
                                      for b in (pelvis,hip)] + [direction*tilt]))
    travel = measurements[1]-measurements[0]
    return dict(stance=stance,scale=row['scale'],sample_s=float(t[best]),
                loaded_contact_margin_m=samples[best]['margin_m'],
                com_lateral_speed_m_s=direction*samples[best]['speed_m_s'],
                both_shoes_until_s=float(t[end]) if end < len(t) else None,
                first_nonsole_contact_s=float(t[impacts[0]]) if len(impacts) else None,
                pelvis_toward_stance_relative_ankle_m=travel[0],
                hip_toward_stance_relative_ankle_m=travel[1],
                outward_shoe_edge_elevation_change_deg=travel[2],
                stance_share=float(loads[best,side]/loads[best,:2].sum()))


if __name__ == '__main__':
    result = {}
    for name in ['center-gated-results','flat-center-gated-results','hips-center-gated-results','flat-hips-center-gated-results']:
        result[name] = [measure(row) for row in json.loads((here/(name+'.json')).read_text())]
    (here/'transfer-posture.json').write_text(json.dumps(result,indent=2)+'\n')
