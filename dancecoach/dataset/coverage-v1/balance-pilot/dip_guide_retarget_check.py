"""Compare the shared physical guide with the three measured donor performances on the same clock."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from verify_support_transfer import ROOT
from world_reference import BODIES, calibrated_head, reference


def peak(a,b,t):
    dist=1000*np.linalg.norm(a-b,axis=2)
    i,j=np.unravel_index(dist.argmax(),dist.shape)
    return dict(peak_mm=float(dist[i,j]),joint=BODIES[j],time_s=float(t[i]),rms_mm=float(np.sqrt(np.mean(dist**2))))


def check(directory,bank=None):
    with np.load(directory/'left-rig.npz') as data:
        t,neutral,calibrated_hash=data['guide_time_s'],data['neutral'],data['guide_sha256'].item()
    calibrated=directory/('calibrated.npz' if (directory/'calibrated.npz').exists() else 'guides.npz')
    assert digest(calibrated)==calibrated_hash
    with np.load(calibrated) as data:
        idx=np.minimum(20+np.arange(len(t)),len(data['time_s'])-1)
        np.testing.assert_allclose(t,data['time_s'][idx])
        poses=data['targets'][0,idx]
    physical=read(ROOT/'verified-terminal-effort.json')
    rows=[]
    if bank is not None:
        assert read(bank/'request.json')['rig_reference_sha256']==digest(directory/'left-rig.npz')
        clips=read(bank/'model-replay.json')['rows']
    else:
        clips=[]
    for parent in physical:
        src=HERE/parent['trial']
        xml=Path(read(src/'report.json')['rig'])/'actuated_model.xml'
        assert parent['prepared_pass'] and parent['physics_sha256']==digest(xml)
        assert parent['native_trajectory_sha256']==digest(src/'native-poses.npz')
        m=mj.MjModel.from_xml_path(str(xml))
        d=mj.MjData(m)
        ids=[m.body('body_'+name).id for name in BODIES]
        with np.load(src/'native-poses.npz') as states:
            idx=np.rint(t/m.opt.timestep).astype(int)
            np.testing.assert_allclose(states['time_s'][idx],t,atol=1e-9)
            q=states['qpos'][idx]
        actual=np.empty((len(q),len(ids),3))
        for i,pose in enumerate(q):
            d.qpos[:]=pose
            mj.mj_kinematics(m,d)
            actual[i]=d.xpos[ids]
        axis=actual[0,2]-actual[0,1]
        yaw=Rotation.from_rotvec([0,0,-np.arctan2(axis[1],axis[0])])
        actual=yaw.apply(actual.reshape(-1,3)).reshape(actual.shape)
        def registered(raw):
            clock,ref=reference(m,raw,20)
            ref[:,13]=calibrated_head(m,ref,neutral)
            return ref,clock
        target,clock=registered(poses)
        # One translation for the entire trace. Every decoded source uses the same toe-midpoint convention.
        actual+=target[0,[10,11]].mean(0)-actual[0,[10,11]].mean(0)
        decoded=[]
        for record in clips:
            motion=bank/record['clip']/'motion.npz'
            assert digest(motion)==record['sha256']
            with np.load(motion) as raw:
                generated,_=registered(raw['positions_y_up'])
            decoded.append(dict(clip=record['clip'],decoded_to_parent=peak(generated,actual,clock),
                                decoded_to_guide=peak(generated,target,clock)))
        rows.append(dict(build=parent['build'],parent_trial=parent['trial'],native_sha256=parent['native_trajectory_sha256'],
                         physical_guide_to_parent=peak(target,actual,clock),decoded=decoded,
                         first_50ms_peak_joint_travel_mm=float(1000*np.linalg.norm(actual[1]-actual[0],axis=1).max())))
    out=(bank or directory)/'measured-parents.json'
    out.write_text(json.dumps(dict(source_guide_sha256=calibrated_hash,first_parent_time_s=float(t[0]),
        convention="One initial hip yaw and toe-midpoint translation. Source clock seconds appear in error reports.",
        rows=rows),indent=2)+'\n')
    print([(row['build'],round(row['physical_guide_to_parent']['peak_mm'],2),round(row['first_50ms_peak_joint_travel_mm'],2)) for row in rows])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('guide_directory',type=Path)
    p.add_argument('--bank',type=Path)
    a=p.parse_args()
    check(a.guide_directory,a.bank)
