"""Compare bounded swing-toe preparation and whole-body correction around measured liftoff."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from contact_inverse import plan_forces
from dip_guided_balance import read
from dip_shared_shoes import fit
from omni_alignment import HERE, run
from omni_replay_guides import digest
from verify_support_transfer import audit
from world_reference import calibrated_head, reference


def smooth(x):
    u=np.clip(x,0,1)
    return u**3*(10-15*u+6*u*u)


def compare(job):
    decision,correct=job
    parent=read(decision)['native']
    trial=decision.parent
    info=read(trial/'report.json')
    rig=Path(info['rig'])
    src=Path(info['source'])
    xml=rig/'actuated_model.xml'
    for path,key in [(trial/'plan.npz','plan_sha256'),(trial/'native-poses.npz','native_trajectory_sha256'),
                     (src/'motion.npz','original_sha256'),(xml,'physics_sha256')]:
        assert digest(path)==parent[key]
    m=mj.MjModel.from_xml_path(str(xml))
    support=src.parent.name.split('-')[0]
    swing='left' if support=='right' else 'right'
    assert parent['action_pass']
    with np.load(src/'motion.npz') as z:
        t,target=reference(m,z['positions_y_up'],read(src/'generation.json')['fps'])
    target[:,13]=calibrated_head(m,target,info['head_calibration_chest_local'])
    target[:,:,2]+=info['installation_vertical_shift_m']
    with np.load(trial/'plan.npz') as z:
        np.testing.assert_array_equal(t,z['time_s'])
        q=z['qpos']
        torque=z['torque_nm']
        initial=z['initial_ctrl']
    ids=np.rint(t/m.opt.timestep).astype(int)
    with np.load(trial/'native-poses.npz') as z,np.load(trial/'trajectory.npz') as history:
        np.testing.assert_allclose(t,z['time_s'][ids],atol=1e-10)
        states=z['qpos'][ids]
        loads=history['load_N'][np.maximum(ids-1,0)]
    phase=parent['upright_clear_hold_s'][0]
    # Open the forefoot shortly before it clears the floor. The previous physical
    # execution supplies the measured release time and the current side.
    envelope=smooth((t-phase+.32)/.12)*(1-smooth((t-phase-.02)/.26))
    tag='swing-toe-preparation'+('-whole-body' if correct else '')
    out=trial.with_name(tag)
    out.mkdir(exist_ok=True)
    if correct:
        delta,_=fit(m,states,target,loads,.6,13.5,support=support)
        for i,pose in enumerate(q):
            # Keep the verified endpoint installation while fading in pose corrections.
            strength=smooth(min(t[i],t[-1]-t[i])/.35)
            mj.mj_integratePos(m,pose,delta[i],strength)
    hinges={name:m.joint('joint_'+swing+'_'+name) for name in ('mtp','ankle')}
    for name,angle in [('mtp',.10),('ankle',.014)]:
        joint=hinges[name]
        axis=joint.axis
        assert abs(axis[0])>.99
        adr=int(joint.qposadr[0])
        q[:,adr]=np.clip(q[:,adr]+axis[0]*angle*envelope,joint.range[0]+.001,joint.range[1]-.001)
    estimate=plan_forces(m,q,t,support,initial)
    np.savez_compressed(out/'plan.npz',time_s=t,qpos=q,torque_nm=torque,initial_ctrl=initial,forefoot_envelope=envelope,
                        unsupported_root=estimate['unsupported_root'])
    run(rig,src,out,True,False,False,False,False,True,motion_contacts=True,head_calibration=info['head_calibration_chest_local'],
        prepared_qpos=q,planned_torques=torque,moving_start=(q[0],initial,info['installation_vertical_shift_m'],info['loaded_start_transition_s']))
    (out/'check.json').write_text(json.dumps(dict(rig_sha256=parent['physics_sha256'],source_sha256=parent['original_sha256'],
                                              plan_sha256=digest(out/'plan.npz')),indent=2)+'\n')
    result=dict(build=parent['build'],fit_generated=correct,parent_native_sha256=parent['native_trajectory_sha256'],release_s=phase,native=audit(out))
    (out/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('--clip',required=True)
    args=p.parse_args()
    args.bank=args.bank.resolve()
    trials=sorted((args.bank/'physics').glob(f'mri-*/{args.clip}/right-guide-control-installed/decision.json'))
    assert len(trials)==3
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(compare,[(t,correct) for correct in (False,True) for t in trials]))
    (args.bank/'physics'/f'{args.clip}-forefoot.json').write_text(json.dumps(rows,indent=2)+'\n')
    print([(r['build'],r['fit_generated'],r['native']['original_pass']) for r in rows])
