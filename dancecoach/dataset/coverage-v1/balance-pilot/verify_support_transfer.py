"""Verify assigned clips, registration, planned and realized poses and action on the native clock."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from equilibrium_stance import ROOT
from omni_alignment import HERE
from pose_admission import first_pose_violation
from world_reference import BODIES,reference,calibrated_head,sample

MODE='inverse-pressure-transfer-share-smooth1.5-corrected-settle'


def audit(folder):
    prior=json.loads((folder/'report.json').read_text())
    check=json.loads((folder/'check.json').read_text())
    src=Path(prior['source'])
    xml=Path(prior['rig'])/'actuated_model.xml'
    for file,key in [(xml,'rig_sha256'),(src/'motion.npz','source_sha256'),(folder/'plan.npz','plan_sha256')]:
        assert sha256(file.read_bytes()).hexdigest()==check[key]
    m=mj.MjModel.from_xml_path(str(xml))
    ids=[m.body('body_'+b).id for b in BODIES]
    real,planned=mj.MjData(m),mj.MjData(m)
    with np.load(folder/'native-poses.npz') as archive:
        states=archive['qpos']
        ticks=archive['time_s']
    with np.load(folder/'trajectory.npz') as z:
        load=z['load_N']
        archived=z['actual']
        ref50=z['command']
        archived_time=z['time_s']
    with np.load(folder/'plan.npz') as z:
        q=z['qpos']
        key_time=z['time_s']
        residual=z['unsupported_root']
    span=next(r['absolute']['hold']['interval_s'] for r in json.loads((src.parents[1]/'screen.json').read_text())['rows']
              if r['path']==str(src.relative_to(HERE)))
    source_rate=json.loads((src/'generation.json').read_text())['fps']
    with np.load(src/'motion.npz') as raw:
        source_time,source=reference(m,raw['positions_y_up'],source_rate)
    neutral=json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
    source[:,13]=calibrated_head(m,source,neutral)
    source[:,:,2]+=prior['installation_vertical_shift_m']
    raw_goal=sample(source_time,source,ticks)
    np.testing.assert_array_equal(source_time,key_time)
    np.testing.assert_allclose(np.diff(ticks),m.opt.timestep,atol=1e-12)
    assert len(states)==len(ticks)==len(load)+1
    vel=np.zeros((len(q),m.nv))
    for i in range(len(q)-1):
        mj.mj_differentiatePos(m,vel[i],1/source_rate,q[i],q[i+1])
    realized=np.empty_like(raw_goal)
    goal=np.empty_like(raw_goal)
    min_free=np.empty(len(ticks))
    up=np.empty(len(ticks))
    depth=np.zeros((len(ticks),2))
    side=int(src.parent.name.startswith('right'))
    free_name='left' if side else 'right'
    sole=[i for i in range(m.ngeom) if m.geom(i).name.startswith('sole_'+free_name+'_')]
    floor=m.geom('floor').id
    for k,t in enumerate(ticks):
        i=min(int(t*source_rate),len(q)-1)
        planned.qpos[:]=q[i]
        mj.mj_integratePos(m,planned.qpos,vel[i],t-key_time[i])
        mj.mj_kinematics(m,planned)
        real.qpos[:]=states[k]
        mj.mj_fwdPosition(m,real)
        realized[k]=real.xpos[ids]
        goal[k]=planned.xpos[ids]
        up[k]=real.xmat[ids[0],8]
        for c in real.contact:
            j=int(floor not in c.geom)
            depth[k,j]=max(depth[k,j],-c.dist)
        min_free[k]=min(mj.mj_geomDistance(m,real,floor,g,2.,None) for g in sole)
    inds=np.rint(archived_time/m.opt.timestep).astype(int)
    np.testing.assert_allclose(realized[inds],archived,atol=1e-8,rtol=0.)
    np.testing.assert_allclose(goal[inds],ref50,atol=1e-8,rtol=0.)
    execution=np.linalg.norm(realized-goal,axis=2)
    source_error=np.linalg.norm(realized-raw_goal,axis=2)
    edit=np.linalg.norm(goal-raw_goal,axis=2)
    k,j=np.unravel_index(execution.argmax(),execution.shape)
    sole_only=(load[:,:2].sum(1)>0)&(load[:,2]==0)
    support=sole_only&(load[:,1-side]==0)&(min_free[:-1]>=.03)
    upright=support&(up[:-1]>=np.cos(np.deg2rad(15)))
    edges=np.flatnonzero(np.diff(np.r_[False,upright,False])).reshape(-1,2)
    best=edges[np.argmax(np.diff(edges,axis=1))] if len(edges) else np.array([0,0])
    bound=first_pose_violation(m,real,states,ticks)
    requested=(ticks[:-1]>=span[0])&(ticks[:-1]<span[1])
    action=bool(np.diff(best)[0]*m.opt.timestep>=2 and load[0,:2].min()>0 and load[-1,:2].min()>0 and sole_only.all())
    physical=bool(action and bound is None and depth.max()<=.001)
    return dict(build=folder.parents[1].name,trial=str(folder.relative_to(HERE)),source=str(src.relative_to(HERE)),
                original_sha256=check['source_sha256'],physics_sha256=check['rig_sha256'],plan_sha256=check['plan_sha256'],
                native_trajectory_sha256=sha256((folder/'native-poses.npz').read_bytes()).hexdigest(),
                native_states=len(ticks),steps=len(load),sole_only_steps=int(sole_only.sum()),action_pass=action,
                upright_clear_hold_s=(best*m.opt.timestep).tolist(),source_hold_s=span,
                requested_hold_qualified_fraction=float(upright[requested].mean()),
                max_floor_indentation_mm=1000*float(depth[:,0].max()),max_body_overlap_mm=1000*float(depth[:,1].max()),
                first_pose_violation=bound,max_edit_cm=100*float(edit.max()),max_source_error_cm=100*float(source_error.max()),
                max_plan_error_cm=100*float(execution.max()),peak_joint=BODIES[j],peak_time_s=float(ticks[k]),
                final_plan_error_cm=100*float(execution[-1].max()),final_source_error_cm=100*float(source_error[-1].max()),
                feasible_wrench_ticks=int(((np.linalg.norm(residual[:,:3],axis=1)<.01)&(np.linalg.norm(residual[:,3:],axis=1)<.01)).sum()),
                total_wrench_ticks=len(q),prepared_pass=bool(physical and execution.max()<.01),
                original_pass=bool(physical and source_error.max()<.01))


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(audit,sorted(ROOT.glob('mri-*/*/'+MODE))))
    (ROOT/'verified-prepared-transfer.json').write_text(json.dumps(rows,indent=2)+'\n')
    for row in rows:
        print(row['build'],row['max_plan_error_cm'],row['first_pose_violation'],row['upright_clear_hold_s'])
