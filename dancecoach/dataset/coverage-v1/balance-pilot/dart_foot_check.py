"""Attribute native-time toe error to ankle position and ankle-to-toe direction."""
import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np

from omni_alignment import HERE
from world_reference import BODIES,reference,sample


def inspect(row):
    folder=HERE/row['trial']
    info=json.loads((folder/'report.json').read_text())
    model=mj.MjModel.from_xml_path(str(Path(info['rig'])/'actuated_model.xml'))
    d=mj.MjData(model)
    ids=[model.body('body_'+s).id for s in ('left_ankle','right_ankle','left_toe','right_toe')]
    src=HERE/row['source']
    rate=json.loads((src/'generation.json').read_text())['fps']
    with np.load(src/'motion.npz') as f:
        raw=f['positions_y_up']
        ts,registered=reference(model,raw,rate)
    registered[:,:,2]+=info['installation_vertical_shift_m']
    with np.load(folder/'native-poses.npz') as f:
        ticks=f['time_s']
        actual=[]
        for pose in f['qpos']:
            d.qpos[:]=pose
            mj.mj_kinematics(model,d)
            actual.append(d.xpos[ids].copy())
    actual=np.array(actual)
    expected=sample(ts,registered,ticks)[:,[BODIES.index(model.body(i).name[5:]) for i in ids]]
    error=expected-actual
    i,side=np.unravel_index(np.linalg.norm(error[:,2:],axis=2).argmax(),(len(ticks),2))
    raw_ids=[7+side,10+side]
    key=int(np.rint(ticks[i]*rate))
    key=min(key,len(raw)-1)
    ankle_error=error[i,side]
    ray_error=error[i,side+2]-ankle_error
    np.testing.assert_allclose(ankle_error+ray_error,error[i,side+2])
    return dict(build=row['build'],time_s=float(ticks[i]),foot=('left','right')[side],
                world_toe_error_cm=float(100*np.linalg.norm(error[i,side+2])),
                ankle_error_vector_cm=(ankle_error*100).tolist(),ray_error_vector_cm=(ray_error*100).tolist(),
                generated_marker_displacement_from_start_cm=(100*np.linalg.norm(raw[key,raw_ids]-raw[0,raw_ids],axis=1)).tolist(),
                registered_marker_displacement_from_start_cm=(100*np.linalg.norm(expected[i,[side,2+side]]-expected[0,[side,2+side]],axis=1)).tolist(),
                physical_marker_displacement_from_start_cm=(100*np.linalg.norm(actual[i,[side,2+side]]-actual[0,[side,2+side]],axis=1)).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',type=Path)
    root=parser.parse_args().bank
    rows=json.loads((root/'double-support-bounded.json').read_text())
    (root/'foot-errors.json').write_text(json.dumps([inspect(r) for r in rows],indent=2)+'\n')
