"""Return a rig-feasible arm guide to the generator after an overhead reach saturates the shoulder."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def guided_sweep(model,keys,side):
    """Interpolate the installed posture and a reachable overhead key on the physical rig."""
    data=mj.MjData(model)
    wrist=model.body(f'body_{side}_wrist').id
    head=model.geom('surface_head_volume')
    heights=[]
    for pose in keys:
        data.qpos[:]=pose
        mj.mj_kinematics(model,data)
        heights.append(data.xpos[wrist,2]-data.geom_xpos[head.id,2]-head.size[0])
    peak=int(np.argmax(heights))
    if heights[peak]<=0:
        raise ValueError('Guide endpoint must reach above the physical crown')
    ends=keys[[0,peak]].copy()
    keys[:]=ends[0]
    phase=np.linspace(0,2,len(keys))
    stroke=np.minimum(phase,2-phase)
    fraction=stroke**3*(10-15*stroke+6*stroke**2)
    for name in ('shoulder','elbow','wrist'):
        j=model.joint(f'joint_{side}_{name}')
        adr=int(j.qposadr[0])
        if j.type[0]==mj.mjtJoint.mjJNT_BALL:
            rotations=Rotation.from_quat(ends[:,adr:adr+4],scalar_first=True)
            keys[:,adr:adr+4]=Slerp([0,1],rotations)(np.clip(fraction,0,1)).as_quat(scalar_first=True)
        else:
            assert j.type[0]==mj.mjtJoint.mjJNT_HINGE
            keys[:,adr]=ends[0,adr]+fraction*(ends[1,adr]-ends[0,adr])
    return dict(overhead_key_frame=peak,original_key_clearance_m=float(heights[peak]),
                sweep='minimum-jerk out and return between rig joint orientations, other arm held')


def generate(trial,destination,hand_space=False,retrace=False,sweep=False):
    report=json.loads((trial/'report.json').read_text())
    source=Path(report['source'])
    parent=json.loads((source.parent.parent/'manifest.json').read_text())
    meta=json.loads((source/'generation.json').read_text())
    rig=Path(report['rig'])/'actuated_model.xml'
    model=mj.MjModel.from_xml_path(str(rig))
    data=mj.MjData(model)
    side=meta['action'].removeprefix('raise-')
    with np.load(trial/'plan.npz') as f:
        keys=f['qpos']
    with np.load(source/'motion.npz') as f:
        raw=f['positions_y_up'].copy()
        axes=f['world_axes']
    lateral=raw[0,2]-raw[0,1]
    lateral[1]=0.
    lateral/=np.linalg.norm(lateral)
    up=np.array([0.,1.,0.])
    basis=np.array([lateral,np.cross(up,lateral),up])
    rhs=[model.body(f'body_{s}_{part}').id for part in ('shoulder','elbow','wrist') for s in ('left','right')]
    constraints={}
    if side in ('left','right'):
        joint=model.joint(f'joint_{side}_shoulder')
        addr=int(joint.qposadr[0])
        current=Rotation.from_quat(keys[:,addr:addr+4],scalar_first=True).as_rotvec()
        angles=np.linalg.norm(current,axis=1)
        # Reserve 15 degrees at the shoulder for decoder and retargeting differences.
        # A smooth upper bound avoids a speed discontinuity at the transition.
        limit=joint.range[1]-np.deg2rad(15)
        width=np.deg2rad(4)
        capped=angles-width*np.logaddexp(0.,(angles-limit)/width)
        keys[:,addr:addr+4]=Rotation.from_rotvec(current*(capped/np.maximum(angles,1e-12))[:,None]).as_quat(scalar_first=True)
        constraints.update(joint_limit_deg=float(np.degrees(joint.range[1])),
                           max_before_deg=float(np.degrees(angles.max())),max_after_deg=float(np.degrees(capped.max())))
    if sweep:
        constraints.update(guided_sweep(model,keys,side))
    if hand_space:
        from dart_arm_space import separate
        constraints['hand_clearance']=separate(model,keys)
    points=[]
    for pose in keys:
        data.qpos[:]=pose
        mj.mj_kinematics(model,data)
        points.append(data.xpos[rhs].copy())
    world=np.array(points)
    lengths=np.linalg.norm(raw[:,18:22]-raw[:,16:20],axis=2)
    for i in range(2):
        for first,last in ((0,2),(2,4)):
            length=lengths[:,first+i]
            direction=world[:,last+i]-world[:,first+i]
            direction/=np.linalg.norm(direction,axis=1)[:,None]
            raw[:,16+last+i]=raw[:,16+first+i]+(direction@basis)*length[:,None]
            recovered=(raw[:,16+last+i]-raw[:,16+first+i])@basis.T/length[:,None]
            np.testing.assert_allclose(recovered,direction,atol=1e-5)
    if retrace:
        if side not in ('left','right'):
            raise ValueError('Retracing expects a reach')
        j=int(side=='right')
        peak=int(np.argmax(raw[:,20+j,1]-raw[:,16+j,1]))
        if not 2<peak<len(raw)-2:
            raise ValueError('The reach needs a rising interval before the peak')
        # Reverse the actual shoulder-relative ascent, preserving its arm plane
        # through the descent. The generator is free to vary the resulting clip.
        offsets=raw[:,18:22]-raw[:,[16,17,16,17]]
        phase=np.linspace(0.,2*np.pi,len(raw))
        t=.5*peak*(1-np.cos(phase))
        lo=t.astype(int)
        hi=np.minimum(lo+1,peak)
        frac=(t-lo)[:,None,None]
        raw[:,18:22]=raw[:,[16,17,16,17]]+offsets[lo]*(1-frac)+offsets[hi]*frac
        constraints['retraced_guide_peak_frame']=peak
    destination.mkdir(parents=True,exist_ok=False)
    output=destination/'motion.npz'
    np.savez_compressed(output,positions_y_up=raw,world_axes=axes)
    record=dict(action=meta['action'],kind='arm guide derived from a bounded MuJoCo joint plan',
                source=source.name,source_sha256=meta['sha256'],plan_sha256=sha256((trial/'plan.npz').read_bytes()).hexdigest(),
                rig_sha256=sha256(rig.read_bytes()).hexdigest(),guide_family_sha256=parent.get('guide_family_sha256') or parent['arm_guide_sha256'],
                fps=meta['fps'],frames=len(keys),**constraints,
                sha256=sha256(output.read_bytes()).hexdigest())
    (destination/'generation.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--hand-space',action='store_true')
    interpolation=parser.add_mutually_exclusive_group()
    interpolation.add_argument('--retrace',action='store_true',help='Guide the descent along the reachable ascent in reverse')
    interpolation.add_argument('--sweep',action='store_true',help='Guide a smooth rotation between the installed and elevated arm postures')
    args=parser.parse_args()
    generate(args.trial,args.output,args.hand_space,args.retrace,args.sweep)
