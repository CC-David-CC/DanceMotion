"""Bound tracking error from joint-center distances and the compiled rig's joint limits."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, calibrated_head, reference


def constraints(m):
    d=mj.MjData(m)
    mj.mj_kinematics(m,d)
    rest=d.xpos.copy()
    names={m.body('body_'+name).id:i for i,name in enumerate(BODIES)}
    out=[]
    for c in names:
        b=int(m.body_parentid[c])
        a=int(m.body_parentid[b])
        if a not in names or b not in names:
            continue
        def hinges(body):
            return range(m.body_jntadr[body],m.body_jntadr[body]+m.body_jntnum[body])
        joints=list(hinges(b))
        if len(joints)>1 or any(np.any(m.jnt_pos[j]) or int(m.jnt_type[j]) not in (int(mj.mjtJoint.mjJNT_HINGE),int(mj.mjtJoint.mjJNT_BALL))
                                for body in (b,c) for j in hinges(body)):
            continue
        if joints and not m.jnt_limited[joints[0]]:
            continue
        if not joints:
            low=high=np.linalg.norm(rest[c]-rest[a])
        elif int(m.jnt_type[joints[0]])==int(mj.mjtJoint.mjJNT_BALL):
            j=joints[0]
            np.testing.assert_array_equal(m.qpos0[m.jnt_qposadr[j]:m.jnt_qposadr[j]+4],[1,0,0,0])
            v,w=rest[b]-rest[a],rest[c]-rest[b]
            l,h=np.linalg.norm(v),np.linalg.norm(w)
            theta=np.arccos(np.clip(v@w/(l*h),-1,1))
            radius=m.jnt_range[j,1]
            angles=[min(np.pi,theta+radius),max(0.,theta-radius)]
            low,high=np.sqrt(np.maximum(0,l*l+h*h+2*l*h*np.cos(angles)))
        else:
            j=joints[0]
            def squared(angle):
                d.qpos[:]=m.qpos0
                d.qpos[m.jnt_qposadr[j]]=angle
                mj.mj_kinematics(m,d)
                v=d.xpos[c]-d.xpos[a]
                return v@v
            origin,opposite=squared(0.),squared(np.pi)
            offset=(origin+opposite)/2
            phase=np.arctan2(squared(np.pi/2)-offset,origin-offset)
            lo,hi=m.jnt_range[j]
            critical=phase+np.pi*np.arange(np.ceil((lo-phase)/np.pi),np.floor((hi-phase)/np.pi)+1)
            distances=np.sqrt([squared(t) for t in [lo,hi,*critical]])
            low,high=distances.min(),distances.max()
        out.append((names[a],names[b],names[c],float(low),float(high)))
    return out


def bounds(target,rules,times):
    rows=[]
    for a,b,c,lo,hi in rules:
        distances=np.linalg.norm(target[:,a]-target[:,c],axis=-1)
        # Moving each endpoint by e can change their separation by at most 2e.
        bound=500*np.maximum.reduce([lo-distances,distances-hi,np.zeros_like(distances)])
        tick=int(bound.argmax())
        rows.append(dict(joints=[BODIES[j] for j in (a,b,c)],range_m=[lo,hi],
                         lower_mm=float(bound[tick]),time_s=float(times[tick])))
    return max(rows,key=lambda r:r['lower_mm'])


def evaluate(folder,matrix):
    rig_rows={r['build']:r['native'] for r in read(matrix) if r['native']['original_pass']}
    neutral=read(HERE/'omni-alignment/neutral-head.json')['neutral_ray']
    rows=[]
    for build,n in rig_rows.items():
        trial=HERE/n['trial']
        xml=Path(read(trial/'report.json')['rig'])/'actuated_model.xml'
        assert digest(xml)==n['physics_sha256']
        m=mj.MjModel.from_xml_path(str(xml))
        rules=constraints(m)
        with np.load(trial/'trajectory.npz') as z:
            control=bounds(z['actual'],rules,z['time_s'])
            assert control['lower_mm']<.001,control
        for row in read(folder/'direction-screens.json')['rows']:
            src=HERE/row['source']
            assert digest(src/'motion.npz')==row['source_sha256']
            with np.load(src/'motion.npz') as raw:
                t,target=reference(m,raw['positions_y_up'],read(src/'generation.json')['fps'])
            target[:,13]=calibrated_head(m,target,neutral)
            best=bounds(target,rules,t)
            rows.append(dict(build=build,source=row['source'],rig_sha256=n['physics_sha256'],rules=len(rules),
                             strongest=best,excludes_one_cm=best['lower_mm']>=10))
    (folder/'reach-bounds.json').write_text(json.dumps(rows,indent=2)+'\n')
    candidates=[r for r in read(folder/'direction-screens.json')['rows'] if r['candidate']]
    possible=[]
    excluded=[]
    for source in candidates:
        checked=[r for r in rows if r['source']==source['source']]
        assert {r['build'] for r in checked}=={'mri-baseline','mri-small','mri-large'}
        invalid=[r for r in checked if r['excludes_one_cm']]
        entry=dict(source=source['source'],source_sha256=source['source_sha256'],
                   lower_bound_mm={r['build']:r['strongest']['lower_mm'] for r in checked})
        if invalid:
            excluded.append(entry)
        else:
            possible.append(entry)
    selection=dict(source_screen_sha256=digest(folder/'direction-screens.json'),
                   distance_bounds_sha256=digest(folder/'reach-bounds.json'),
                   explanation='A pair of target joint centers exceeds the possible distance interval by at least 20 mm on an excluded rig. Each endpoint can absorb less than 10 mm. Surviving this necessary test still requires native execution.',
                   excluded_on_at_least_one_rig=excluded,remaining_for_all_rig_control_tests=possible)
    (folder/'all-rig-reach.json').write_text(json.dumps(selection,indent=2)+'\n')
    print(sum(r['excludes_one_cm'] for r in rows),len(rows),max(r['strongest']['lower_mm'] for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('matrix',type=Path)
    a=p.parse_args()
    evaluate(a.folder,a.matrix)
