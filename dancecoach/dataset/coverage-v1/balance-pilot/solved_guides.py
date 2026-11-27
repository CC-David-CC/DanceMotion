"""Feed a native-verified physical left balance back to OmniControl. Preserve its right-hand control."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from omni_alignment import HERE
from omni_replay_guides import digest,to_humanml
from verify_support_transfer import ROOT
from world_reference import reference,sample


if __name__=='__main__':
    # The small rig passed the original native verification of the terminally
    # eased trial. Keep that specific parent and its complete simulation record.
    accepted=next(r for r in json.loads((ROOT/'verified-prepared-transfer.json').read_text()) if r['build']=='mri-small')
    assert accepted['prepared_pass'] and accepted['native_states']==9801
    rig_run=HERE/accepted['trial']
    held=json.loads((rig_run/'report.json').read_text())
    xml=Path(held['rig'])/'actuated_model.xml'
    native=rig_run/'native-poses.npz'
    assert digest(xml)==accepted['physics_sha256'] and digest(native)==accepted['native_trajectory_sha256']
    anchor_file=HERE.parent/'shards/stand-261128064-baseline/motion.npz'
    old=HERE/'omni-replay-feedback'
    baseline=json.loads((old/'lineage.json').read_text())
    assert digest(anchor_file)==baseline['anchor_sha256'] and digest(old/'guides.npz')==baseline['guides_sha256']
    with np.load(old/'guides.npz') as z:
        paths=z['targets'].copy()
        joints=z['joints']
        times=z['time_s']
    from world_reference import BODIES
    model=mj.MjModel.from_xml_path(str(xml))
    ids=[model.body('body_'+b).id for b in BODIES]
    data=mj.MjData(model)
    with np.load(native) as z:
        idx=np.rint(times/model.opt.timestep).astype(int)
        np.testing.assert_allclose(z['time_s'][idx],times)
        xyz=[]
        for q in z['qpos'][idx]:
            data.qpos[:]=q
            mj.mj_kinematics(model,data)
            xyz.append(data.xpos[ids].copy())
    xyz=np.asarray(xyz)
    with np.load(anchor_file) as z:
        paths[0]=to_humanml(xyz,z['positions_y_up'][0])
    _,retarget=reference(model,paths[0],20)
    translation=(xyz[0,[10,11]]-retarget[0,[10,11]]).mean(axis=0)
    error=np.linalg.norm(xyz[:,joints]-(retarget[:,joints]+translation),axis=2)
    out=HERE/'solved-guides'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'guides.npz',targets=paths,joints=joints,time_s=times)
    lineage=dict(guide_sha256=digest(out/'guides.npz'),anchor_sha256=digest(anchor_file),joints=joints.tolist(),
                 old_guides_sha256=baseline['guides_sha256'],right_control=baseline['parents'][1],
                 left_physics=accepted,roundtrip_cm=(error.max(axis=0)*100).tolist())
    (out/'lineage.json').write_text(json.dumps(lineage,indent=2)+'\n')
    print('Worst guide round-trip error (cm)',error.max()*100)
