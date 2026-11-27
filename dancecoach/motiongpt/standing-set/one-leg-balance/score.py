"""Measure prompted source poses and archived MuJoCo single-support intervals."""
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

here = Path(__file__).resolve().parent
rig = here.parents[3]/'data/mujoco_step66/actuated_model.xml'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def longest(times, mask, positions=None):
    """Sample-to-sample span; bound every stance marker's travel from interval start."""
    best = None
    for start in np.flatnonzero(mask):
        end = start
        while end+1 < len(times) and mask[end+1]:
            if positions is not None and np.linalg.norm(positions[end+1]-positions[start],axis=-1).max() > .02:
                break
            end += 1
        if best is None or times[end]-times[start] > times[best[1]]-times[best[0]]:
            best = (start,end)
    if best is None:
        return dict(duration_s=0.,interval_s=None)
    a,b=best
    return dict(duration_s=round(float(times[b]-times[a]),4),interval_s=[float(times[a]),float(times[b])])


def screen(folder, case):
    generation=json.loads((folder/'generation.json').read_text())
    assert all(generation[k]==case[k] for k in ('prompt','seed'))
    with np.load(folder/'motion.npz') as data:
        xyz=data['positions_y_up']
    stance=int(case['stance']=='right')
    free=xyz[:,[7+1-stance,10+1-stance],1]
    foot=xyz[:,[7+stance,10+stance]][:,:,[0,2]]
    lift=(free-free[0]).min(axis=1)
    travel=np.linalg.norm(foot-foot[0],axis=2).max(axis=1)
    hold=longest(np.arange(len(xyz))/generation['fps'],(lift>=.03)&(travel<=.02))
    returned=bool(np.all(abs(free[-1]-free[0])<=.02))
    return dict(stance=case['stance'],sha256=digest(folder/'motion.npz'),frames=len(xyz),
                peak_free_marker_rise_m=float(lift.max()),max_stance_travel_m=float(travel.max()),
                hold=hold,returned=returned,source_pass=returned and hold['duration_s']>=2)


def replay(folder):
    report=json.loads((folder/'report.json').read_text())
    xml=folder/'actuated_model.xml'
    if not xml.exists():xml=rig
    assert digest(xml)==report['rig_sha256']
    m=mj.MjModel.from_xml_path(str(xml))
    d=mj.MjData(m)
    soles=[[i for i in range(m.ngeom) if m.geom(i).name.startswith('sole_'+side+'_')] for side in ('left','right')]
    assert all(soles)
    floor=m.geom('floor').id
    with np.load(folder/'motion.npz') as data:
        times=data['time_s']
        loads=data['ground_normal_N_left_right_other']
        poses=data['realized_qpos']
    np.testing.assert_allclose(np.diff(times),.02,atol=1e-8)
    centers=[[],[]]
    clearance=[]
    up_z=[]
    pelvis=m.body('body_pelvis').id
    for q in poses:
        d.qpos[:]=q
        mj.mj_fwdPosition(m,d)
        up_z.append(d.xmat[pelvis,8])
        clearance.append([min(mj.mj_geomDistance(m,d,floor,i,2.,None) for i in ids) for ids in soles])
        for positions,ids in zip(centers,soles):
            positions.append(d.geom_xpos[ids,:2].copy())
    clearance=np.array(clearance)
    double=(loads[:,:2]>0).all(axis=1)&(loads[:,2]==0)
    sides={}
    for i,side in enumerate(('left','right')):
        free=1-i
        support=(loads[:,i]>0)&(loads[:,free]==0)&(loads[:,2]==0)
        hold=longest(times,support&(clearance[:,free]>=.03),np.array(centers[i]))
        upright_hold=longest(times,support&(clearance[:,free]>=.03)&(np.array(up_z)>=np.cos(np.deg2rad(15))),
                             np.array(centers[i]))
        passed=bool(hold['duration_s']>=2 and double[0] and double[-1] and not np.any(loads[:,2]>0))
        sides[side]=dict(sole_support=longest(times,support),qualified_hold=hold, upright_within_15deg=upright_hold,
                         peak_free_clearance_on_sole_support_m=float(clearance[support,free].max()) if support.any() else None,
                         physics_pass=passed)
    return dict(trial=str(folder.relative_to(here.parents[1])),motion_sha256=digest(folder/'motion.npz'),
                rig_sha256=report['rig_sha256'],frames=len(times),ended_double_support=bool(double[-1]),
                other_floor_load_frames=int(np.sum(loads[:,2]>0)),stance=sides)


if __name__=='__main__':
    protocol=json.loads((here/'protocol.json').read_text())
    sources=[screen(here/f"balance-{c['stance']}-{c['seed']}",c) for c in protocol['cases']]
    archives=sorted((here.parent/'weight-shifts').glob('shift-*/*/report.json'))
    assert len(archives)>=2
    trials=[]
    for case in protocol['cases']:
        clip=here/f"balance-{case['stance']}-{case['seed']}"
        trial,=clip.glob('standing-controller-*/report.json')
        assert json.loads(trial.read_text())['target_sha256']==digest(clip/'motion.npz')
        trials.append(dict(requested_stance=case['stance'],**replay(trial.parent)))
    result=dict(source_screens=sources,prompted_controller_controls=trials,archived_weight_shift_controls=[replay(p.parent) for p in archives])
    (here/'scores.json').write_text(json.dumps(result,indent=2)+'\n')
