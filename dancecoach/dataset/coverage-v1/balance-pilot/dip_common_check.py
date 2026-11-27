"""Independently score the free-coordinate fit against all stored native MuJoCo states."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, calibrated_head, reference, sample


def check(folder,variant=None):
    output=folder if variant is None else folder/variant
    lineage=read(folder/'lineage.json')
    fit=read(output/'geometric-fit.json')
    src=HERE/lineage['source']
    assert fit['goals_sha256']==lineage['goals_sha256']==digest(folder/'goals.npz')
    assert fit['source_sha256']==lineage['source_sha256']==digest(src/'motion.npz')
    assert fit['target_sha256']==digest(output/'geometric-target.npz')
    with np.load(output/'geometric-target.npz') as z:
        proposed=z['positions_y_up']
    rows=[]
    for index,parent in enumerate(lineage['parents']):
        trial=HERE/parent['trial']
        info=read(trial/'report.json')
        xml=Path(info['rig'])/'actuated_model.xml'
        assert digest(xml)==parent['rig_sha256'] and parent['build']==fit['builds'][index]
        assert digest(trial/'native-poses.npz')==parent['native_sha256']
        m=mj.MjModel.from_xml_path(str(xml))
        d=mj.MjData(m)
        ids=[m.body('body_'+name).id for name in BODIES]
        with np.load(trial/'native-poses.npz') as z:
            t,q=z['time_s'],z['qpos']
        keys,target=reference(m,proposed,read(src/'generation.json')['fps'])
        target[:,13]=calibrated_head(m,target,info['head_calibration_chest_local'])
        target[:,:,2]+=info['installation_vertical_shift_m']
        actual=np.empty((len(t),len(ids),3))
        for i,pose in enumerate(q):
            d.qpos[:]=pose
            mj.mj_kinematics(m,d)
            actual[i]=d.xpos[ids]
        dist=1000*np.linalg.norm(actual-sample(keys,target,t),axis=2)
        idx=np.rint(keys/m.opt.timestep).astype(int)
        np.testing.assert_allclose(t[idx],keys,atol=1e-9)
        np.testing.assert_allclose(dist[idx].max(),fit['optimized_peak_mm'][index],atol=1e-6,rtol=0)
        k,j=np.unravel_index(dist.argmax(),dist.shape)
        rows.append(dict(build=parent['build'],native_states=len(t),peak_mm=float(dist[k,j]),joint=BODIES[j],
                         time_s=float(t[k]),final_peak_mm=float(dist[-1].max()),outside_10mm_ticks=int((dist.max(axis=1)>=10).sum())))
    (output/'native-fit-check.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--variant',choices=['minimax'])
    args=p.parse_args()
    check(args.folder,args.variant)
