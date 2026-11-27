"""Compare the original right-stance guide, its 20 Hz samples and generated clips on the recorded 50 Hz clock."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE, MOTION
from omni_replay_guides import digest
from world_reference import BODIES, calibrated_head, reference, sample


def peak(delta,times):
    distance=1000*np.linalg.norm(delta,axis=-1)
    frame,joint=np.unravel_index(distance.argmax(),distance.shape)
    return dict(mm=float(distance[frame,joint]),time_s=float(times[frame]),joint=BODIES[joint])


def audit(banks,folder):
    ref=read(HERE/'solved-guides/lineage.json')['right_control']
    parent=MOTION/ref['trial']
    assert digest(parent/'motion.npz')==ref['realized_sha256'] and digest(parent/'actuated_model.xml')==ref['rig_sha256']
    m=mj.MjModel.from_xml_path(str(parent/'actuated_model.xml'))
    d=mj.MjData(m)
    ids=[m.body('body_'+b).id for b in BODIES]
    floor=m.geom('floor').id
    hinges=[j for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_type[j]==mj.mjtJoint.mjJNT_HINGE]
    world,contacts,violations=[],[],[]
    with np.load(parent/'motion.npz') as z:
        t=z['time_s']-z['time_s'][0]
        use=t<=9.75+1e-10
        t=t[use]
        for tick,q in zip(t,z['realized_qpos'][use],strict=True):
            d.qpos[:]=q
            mj.mj_fwdPosition(m,d)
            world.append(d.xpos[ids].copy())
            for c in d.contact:
                if floor in c.geom and c.dist<-.001:
                    other=c.geom[1] if c.geom[0]==floor else c.geom[0]
                    contacts.append(dict(time_s=float(tick),geom=m.geom(int(other)).name,penetration_mm=-1000*c.dist))
            angles=q[m.jnt_qposadr[hinges]]
            for x in np.flatnonzero((angles<m.jnt_range[hinges,0]-1e-6)|(angles>m.jnt_range[hinges,1]+1e-6)):
                j=hinges[x]
                violations.append(dict(time_s=float(tick),joint=m.joint(j).name,angle_rad=float(angles[x])))
    world=np.array(world)
    with np.load(folder/'right-rig.npz') as z:
        assert z['parent_sha256'].item()==ref['realized_sha256']
        target=z['goal']
        neutral=z['neutral']
    axis=world[0,2]-world[0,1]
    angle=np.arctan2(axis[1],axis[0])
    c,s=np.cos(angle),np.sin(angle)
    world=world@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    world+=target[0,[10,11]].mean(0)-world[0,[10,11]].mean(0)
    native_time=np.arange(len(target))/20
    rows=[]
    for bank in banks:
        for item in read(bank/'model-replay.json')['rows']:
            src=bank/item['clip']
            assert digest(src/'motion.npz')==item['sha256']
            with np.load(src/'motion.npz') as z:
                keys,xyz=reference(m,z['positions_y_up'],20)
            xyz[:,13]=calibrated_head(m,xyz,neutral)
            rows.append(dict(source=str(src.relative_to(HERE)),motion_sha256=item['sha256'],generator_peak=peak(xyz-target,keys),
                             recorded_peak=peak(sample(keys,xyz,t)-world,t)))
    report=dict(donor_sha256=ref['realized_sha256'],clock='seconds since first recorded pose at 0.02 s',
                available_samples=len(t),end_s=float(t[-1]),ideal_20hz_linear_interpolation=peak(sample(native_time,target,t)-world,t),
                floor_over_1mm=contacts,hinge_violations=violations,rows=rows)
    (folder/'guide-replay-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['ideal_20hz_linear_interpolation'],len(violations),contacts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('banks',nargs='+',type=Path)
    a=p.parse_args()
    audit([b.resolve() for b in a.banks],a.folder)
