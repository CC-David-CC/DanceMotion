"""Check both upright holds and their intervening double support on the native clock."""
from pathlib import Path
import json
import sys

import mujoco as mj
import numpy as np
from omni_alignment import HERE
from pose_admission import first_pose_violation
from omni_replay_guides import digest


def check(folder):
    report=json.loads((folder/'report.json').read_text())
    rig=Path(report['rig'])/'actuated_model.xml'
    model=mj.MjModel.from_xml_path(str(rig))
    data=mj.MjData(model)
    floor=model.geom('floor').id
    pelvis=model.body('body_pelvis').id
    soles=[i for i in range(model.ngeom) if model.geom(i).name.startswith('sole_left_')]
    assert soles
    with np.load(folder/'native-poses.npz') as z:
        states,t=z['qpos'],z['time_s']
    with np.load(folder/'trajectory.npz') as z:
        loads=z['load_N']
    assert len(states)==len(loads)+1
    np.testing.assert_allclose(np.diff(t),model.opt.timestep,atol=1e-12)
    hold=np.zeros(len(loads),bool)
    penetration=np.zeros(2)
    for i,q in enumerate(states):
        data.qpos[:]=q
        mj.mj_fwdPosition(model,data)
        for c in data.contact:
            kind=int(floor not in c.geom)
            penetration[kind]=max(penetration[kind],-c.dist)
        if i<len(loads) and loads[i,0]==0 and loads[i,1]>0 and loads[i,2]==0 and data.xmat[pelvis,8]>=np.cos(np.deg2rad(15)):
            hold[i]=all(mj.mj_geomDistance(model,data,floor,g,.04,None)>=.03 for g in soles)
    edges=np.flatnonzero(np.diff(np.r_[False,hold,False])).reshape(-1,2)
    spans=[(float(t[a]),float(t[b])) for a,b in edges if t[b]-t[a]>=2.]
    flat=(loads[:,:2]>0).all(1)
    middle=(t[:-1]>=12)&(t[:-1]<13)
    limits=first_pose_violation(model,data,states,t)
    ok=(len(spans)==2 and spans[0][1]<=12 and spans[1][0]>=13 and flat[middle].all()
        and flat[0] and flat[-1] and (loads[:,:2].sum(1)>0).all() and (loads[:,2]==0).all()
        and penetration.max()<=.001 and limits is None)
    return dict(size=folder.name,native_sha256=digest(folder/'native-poses.npz'),rig_sha256=digest(rig),
                upright_clear_holds_s=spans,intervening_double_support_fraction=float(flat[middle].mean()),
                floor_body_penetration_mm=(penetration*1000).tolist(),first_pose_violation=limits,passes=bool(ok))


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    root=Path(sys.argv[1])
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(check,[root/s for s in ('small','baseline','large')]))
    (root/'native-support.json').write_text(json.dumps(rows,indent=2)+'\n')
