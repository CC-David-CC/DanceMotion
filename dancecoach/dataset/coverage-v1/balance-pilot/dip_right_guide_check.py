"""Measure generated and encoded targets against the physically recorded right-stance guide."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE, MOTION
from omni_replay_guides import digest
from world_reference import BODIES, SLOTS, calibrated_head, reference, sample


def compare(bank, save_reference=None):
    guide = HERE/'dip-feedback-guides/standing-prefix/calibrated.npz'
    parent = read(HERE/'solved-guides/lineage.json')['right_control']
    folder = MOTION/parent['trial']
    request = read(bank/'request.json')
    assert digest(guide)==request['torso_guide_sha256']
    assert digest(folder/'motion.npz')==parent['realized_sha256']
    xml=folder/'actuated_model.xml'
    assert digest(xml)==parent['rig_sha256']
    model=mj.MjModel.from_xml_path(str(xml))
    data=mj.MjData(model)
    ids=[model.body('body_'+name).id for name in BODIES]
    neutral=read(HERE/'omni-alignment/neutral-head.json')['neutral_ray']
    with np.load(guide) as z:
        idx=np.minimum(20+np.arange(200),len(z['time_s'])-1)
        clock=z['time_s'][idx]
        encoded=z['targets'][1,idx]
    with np.load(folder/'motion.npz') as z:
        xyz=[]
        for q in z['realized_qpos']:
            data.qpos[:]=q
            mj.mj_kinematics(model,data)
            xyz.append(data.xpos[ids].copy())
        np.testing.assert_allclose(xyz,z['positions_y_up'][:,SLOTS][...,[0,2,1]]*[1,-1,1],atol=1e-7)
        measured=sample(z['time_s'],np.asarray(xyz),clock+z['time_s'][0])
    axis=measured[0,2]-measured[0,1]
    yaw=np.arctan2(axis[1],axis[0])
    c,s=np.cos(yaw),np.sin(yaw)
    measured=measured@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    def targets(raw):
        _,out=reference(model,raw,20)
        out[:,13]=calibrated_head(model,out,neutral)
        return out
    intended=targets(encoded)
    measured+=intended[0,[10,11]].mean(0)-measured[0,[10,11]].mean(0)
    errors=np.linalg.norm(measured-intended,axis=-1)
    assert errors.max()<.002,errors.max()
    if save_reference:
        mj.mj_resetData(model,data)
        mj.mj_kinematics(model,data)
        np.savez_compressed(save_reference,rest=data.xpos[ids],neutral=neutral,head=model.body('body_head').pos,
                            goal=measured,encoded_target=intended,guide_time_s=clock,stance='right',
                            guide_sha256=digest(guide),parent_sha256=parent['realized_sha256'],rig_sha256=parent['rig_sha256'])
    replay=read(bank/'model-replay.json')
    results=[]
    for row in replay['rows']:
        src=bank/row['clip']
        assert src.parent.name=='right-stance' and digest(src/'motion.npz')==row['sha256']
        with np.load(src/'motion.npz') as z:
            out=targets(z['positions_y_up'])
        distance=1000*np.linalg.norm(out-measured,axis=-1)
        k,j=np.unravel_index(distance.argmax(),distance.shape)
        results.append(dict(clip=src.name,motion_sha256=row['sha256'],peak_mm=float(distance[k,j]),
                            generator_time_s=k/20,joint=BODIES[j],first_pose_peak_mm=float(distance[0].max()),
                            rms_mm=float(np.sqrt(np.mean(distance**2))),final_peak_mm=float(distance[-1].max())))
    result=dict(request_sha256=digest(bank/'request.json'),source_guide_sha256=digest(guide),
                original_native_sha256=parent['realized_sha256'],original_rig_sha256=parent['rig_sha256'],
                prefix_stance=request.get('prefix_stance','left'),encoded_guide_peak_mm=1000*float(errors.max()),rows=results)
    (bank/'right-guide-check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['prefix_stance'],[(r['clip'],round(r['peak_mm'],2),r['joint']) for r in results])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('--save-reference',type=Path)
    args=p.parse_args()
    compare(args.bank.resolve(),args.save_reference)
