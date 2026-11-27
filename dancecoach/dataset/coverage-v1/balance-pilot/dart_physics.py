"""Check the first passing DART source per standing action on three free-root rigs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import mujoco as mj
import numpy as np

from omni_alignment import HERE,run
from pose_admission import first_pose_violation
from run_standing_suite import measure
from world_reference import BODIES,SLOTS,calibrated_head,reference,sample


def evaluate(job):
    src,rig,folder=job
    ray=json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
    run(rig,src,folder,planted=True,source_stance=True,feedback=False,lqr=False,center=False,
        cartesian=True,head_calibration=ray,record_native=True)
    return audit(src,rig,folder)


def audit(src,rig,folder):
    ray=json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
    info=json.loads((src/'generation.json').read_text())
    report=json.loads((folder/'report.json').read_text())
    model=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    d=mj.MjData(model)
    ids=[model.body('body_'+name).id for name in BODIES]
    with np.load(src/'motion.npz') as raw:
        st,source=reference(model,raw['positions_y_up'],info['fps'])
    source[:,13]=calibrated_head(model,source,ray)
    source[:,:,2]+=report['installation_vertical_shift_m']
    with np.load(folder/'native-poses.npz') as f:
        poses,ticks=f['qpos'],f['time_s']
    with np.load(folder/'trajectory.npz') as f:
        load=f['load_N']
        sampled=f['time_s']
        expected=sample(st,source,ticks)
        np.testing.assert_allclose(np.diff(ticks),model.opt.timestep,atol=1e-12,rtol=0)
        actual=np.empty_like(expected)
        for i,pose in enumerate(poses):
            d.qpos[:]=pose
            mj.mj_kinematics(model,d)
            actual[i]=d.xpos[ids]
        index=np.rint(sampled/model.opt.timestep).astype(int)
        np.testing.assert_allclose(actual[index],f['actual'],atol=1e-8,rtol=0)
        np.testing.assert_allclose(expected[index],f['generated'],atol=1e-7,rtol=0)
    assert len(ticks)==len(load)+1
    err=np.linalg.norm(expected-actual,axis=2)
    i,j=np.unravel_index(err.argmax(),err.shape)
    problem=first_pose_violation(model,d,poses,ticks)
    actions=np.zeros((len(ticks),22,3))
    actions[:,SLOTS]=actual[..., [0,2,1]]*[1,1,-1]
    realized=measure(info['action'],actions)
    supported=(load[:,:2].sum(1)>0)&(load[:,2]==0)
    return dict(source=str(src.relative_to(HERE)),trial=str(folder.relative_to(HERE)),build=folder.name,
                source_sha256=info['sha256'],rig_sha256=sha256((rig/'actuated_model.xml').read_bytes()).hexdigest(),
                native_states=len(poses),native_duration_s=float(ticks[-1]),simulated_action=realized,
                peak_error_cm=float(err.max()*100),final_error_cm=float(err[-1].max()*100),
                peak_joint=BODIES[j],peak_time_s=float(ticks[i]),first_pose_violation=problem,
                sole_only_steps=int(supported.sum()),both_shoes_loaded_steps=int(np.sum(load[:,:2].min(axis=1)>0)),steps=len(load),
                qualified=bool(err.max()<.01 and supported.all() and not problem and realized['action_pass'] and realized['in_place']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',type=Path)
    bank=parser.parse_args().bank.resolve()
    rows=json.loads((bank/'action-check.json').read_text())['rows']
    control=json.loads((HERE/'dip-physics-180/verification.json').read_text())
    rigs={row['build']:Path(json.loads((HERE/row['native']['trial']/'report.json').read_text())['rig']) for row in control}
    assert len(rigs)==3
    jobs=[]
    for action in ('stand','raise-left','raise-right','open-arms','right-wave'):
        accepted=[r for r in rows if r['action']==action and r['source_pass']]
        if accepted:
            first=min(accepted,key=lambda r:r['index'])
            jobs.extend((HERE/first['source'],rig,bank/'physics'/action/build) for build,rig in rigs.items())
    with ProcessPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(evaluate,jobs))
    (bank/'physics.json').write_text(json.dumps(results,indent=2)+'\n')
