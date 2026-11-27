"""Score fresh DiP outputs on their conditioning replays before changing the control plans."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, calibrated_head, reference, sample


def score(bank,feedback):
    lineage=read(feedback/'lineage.json')
    assert digest(feedback/'goals.npz')==lineage['goals_sha256']==read(bank/'request.json')['family_reference_sha256']
    clips=read(bank/'model-replay.json')['rows']
    results=[]
    for rig_index,parent in enumerate(lineage['parents']):
        folder=HERE/parent['trial']
        info=read(folder/'report.json')
        xml=Path(info['rig'])/'actuated_model.xml'
        assert digest(xml)==parent['rig_sha256'] and digest(folder/'native-poses.npz')==parent['native_sha256']
        m=mj.MjModel.from_xml_path(str(xml))
        d=mj.MjData(m)
        ids=[m.body('body_'+n).id for n in BODIES]
        with np.load(folder/'native-poses.npz') as f:
            q,t=f['qpos'],f['time_s']
        actual=np.empty((len(q),len(ids),3))
        for i,pose in enumerate(q):
            d.qpos[:]=pose
            mj.mj_kinematics(m,d)
            actual[i]=d.xpos[ids]
        for clip in clips:
            src=bank/clip['clip']
            assert digest(src/'motion.npz')==clip['sha256']
            meta=read(src/'generation.json')
            with np.load(src/'motion.npz') as z:
                keys,target=reference(m,z['positions_y_up'],meta['fps'])
            target[:,13]=calibrated_head(m,target,info['head_calibration_chest_local'])
            target[:,:,2]+=info['installation_vertical_shift_m']
            dist=1000*np.linalg.norm(actual-sample(keys,target,t),axis=2)
            idx=np.rint(keys/m.opt.timestep).astype(int)
            np.testing.assert_allclose(dist[idx].max(),meta['peak_to_feedback_at_generator_times_mm'][rig_index],atol=.002,rtol=0)
            k,j=np.unravel_index(dist.argmax(),dist.shape)
            results.append(dict(clip=src.name,build=parent['build'],source_sha256=clip['sha256'],
                                native_sha256=parent['native_sha256'],peak_mm=float(dist[k,j]),time_s=float(t[k]),
                                worst_joint=BODIES[j],final_mm=float(dist[-1].max()),native_states=len(t)))
    (bank/'conditioning-replays.json').write_text(json.dumps(results,indent=2)+'\n')
    print([(r['clip'],r['build'],round(r['peak_mm'],2)) for r in results])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('feedback',type=Path)
    a=p.parse_args()
    score(a.bank,a.feedback)
