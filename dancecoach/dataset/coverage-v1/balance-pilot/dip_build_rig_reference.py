"""Save the calibrated physical guide and verify its NumPy registration against a measured balance."""
import argparse
import json

import mujoco as mj
import numpy as np

from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, calibrated_head, reference


def main(standing_prefix=False):
    guide=HERE/'dip-feedback-guides/guides.npz'
    calibration=json.loads((guide.parent/'roundtrip.json').read_text())
    assert digest(guide)==calibration['guides_sha256']
    if standing_prefix:
        # Twenty encoder frames end at the same neutral state that starts the scored motion.
        # Keep the authentic physical clock alongside the repeated conditioning samples.
        directory=guide.parent/'standing-prefix'
        directory.mkdir(exist_ok=True)
        for original,name in [(HERE/'solved-guides/guides.npz','base.npz'),(guide,'calibrated.npz')]:
            if name=='base.npz':
                assert digest(original)==json.loads((original.parent/'lineage.json').read_text())['guide_sha256']
            with np.load(original) as z:
                idx=np.r_[np.zeros(20,dtype=int),np.arange(len(z['time_s']))]
                np.savez_compressed(directory/name,targets=z['targets'][:,idx],time_s=z['time_s'][idx],
                                    source_sha256=digest(original),prefix_source='20 repeats of the measured initial standing pose')
        guide=directory/'calibrated.npz'
    parent=json.loads((HERE/'solved-guides/lineage.json').read_text())['left_physics']
    trial=HERE/parent['trial']
    xml=HERE/json.loads((trial/'report.json').read_text())['rig']/'actuated_model.xml'
    assert digest(xml)==parent['physics_sha256'] and digest(trial/'native-poses.npz')==parent['native_trajectory_sha256']
    model=mj.MjModel.from_xml_path(str(xml))
    data=mj.MjData(model)
    ids=[model.body('body_'+x).id for x in BODIES]
    mj.mj_kinematics(model,data)
    rest=data.xpos[ids].copy()
    neutral=np.asarray(json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray'])
    with np.load(guide) as z, np.load(trial/'native-poses.npz') as trace:
        # The planner conditions on 20 prefix frames, generates 200 new frames and holds the final guide point.
        idx=np.minimum(20+np.arange(200),len(z['time_s'])-1)
        guide_time=z['time_s'][idx]
        pose=z['targets'][0,idx]
        _,target=reference(model,pose,20)
        target[:,13]=calibrated_head(model,target,neutral)
        native_idx=np.rint(guide_time/model.opt.timestep).astype(int)
        np.testing.assert_allclose(trace['time_s'][native_idx],guide_time,atol=1e-9)
        actual=[]
        for q in trace['qpos'][native_idx]:
            data.qpos[:]=q
            mj.mj_kinematics(model,data)
            actual.append(data.xpos[ids].copy())
    actual=np.asarray(actual)
    # Establish one yaw using the initial hip axis and translate once at the initial toe midpoint.
    axis=actual[0,2]-actual[0,1]
    theta=np.arctan2(axis[1],axis[0])
    c,s=np.cos(theta),np.sin(theta)
    basis=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    actual=actual@basis
    actual+=target[0,[10,11]].mean(0)-actual[0,[10,11]].mean(0)
    error=np.linalg.norm(actual-target,axis=2)
    assert error.max()<.01,error.max()
    file=guide.parent/'left-rig.npz'
    np.savez_compressed(file,rest=rest,neutral=neutral,head=model.body('body_head').pos,goal=actual,
                        encoded_target=target,guide_time_s=guide_time,rig_sha256=parent['physics_sha256'],
                        parent_sha256=parent['native_trajectory_sha256'],guide_sha256=digest(guide))
    print('peak encoded-guide deviation from physical parent (mm)',1000*error.max())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--standing-prefix',action='store_true')
    main(parser.parse_args().standing_prefix)
