"""Build a three-body feedback fixture from a complete, physically checked one-leg performance."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.distance import pdist, squareform

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, PARENTS, calibrated_head, reference


def make(bank,comparison=None,contact_source=None,development_rig=None):
    if comparison is None:
        comparison=bank/'physics/donor-effort-all-sources.json'
    grouped={}
    evaluated={}
    for row in read(comparison):
        if not row.get('fit_generated',True):
            continue
        n=row.get('native')
        if n is None:
            if not row.get('rejection'):
                raise ValueError('A missing physical trajectory needs an explicit refusal')
            evaluated.setdefault(row['source'],set()).add(row['build'])
            continue
        assert (HERE/n['source']).parents[1]==bank
        grouped.setdefault(n['source'],{})[row['build']]=n
        evaluated.setdefault(n['source'],set()).add(row['build'])
    builds=['mri-small','mri-baseline','mri-large']
    requested_builds=builds.copy()
    if development_rig and not contact_source:
        raise ValueError('An individual development rig requires a named contact-valid source')
    if contact_source:
        rows=grouped[str(contact_source.resolve().relative_to(HERE))]
        if development_rig:
            builds=[development_rig]
        else:
            assert evaluated[str(contact_source.resolve().relative_to(HERE))]==set(builds)
        builds=[b for b in builds if b in rows and rows[b]['action_pass'] and rows[b]['first_pose_violation'] is None
                and max(rows[b]['max_floor_indentation_mm'],rows[b]['max_body_overlap_mm'])<=1
                and rows[b]['sole_only_steps']==rows[b]['steps']]
        if development_rig and not builds:
            raise ValueError('The designated rig failed the contact/action checks')
        if not development_rig and len(builds)<2:
            raise ValueError('Need at least two contact-valid executions for feedback')
    else:
        valid=[rows for rows in grouped.values() if set(rows)==set(builds) and all(n['prepared_pass'] for n in rows.values())]
        rows=min(valid,key=lambda rows:max(n['max_source_error_cm'] for n in rows.values()))
    source=HERE/rows[builds[0]]['source']
    with np.load(source/'motion.npz') as z:
        motion=z['positions_y_up']
    hz=read(source/'generation.json')['fps']
    actuals,rests,heads,parents,checks=[],[],[],[],[]
    for build in builds:
        n=rows[build]
        folder=HERE/n['trial']
        info=read(folder/'report.json')
        xml=Path(info['rig'])/'actuated_model.xml'
        assert digest(xml)==n['physics_sha256'] and digest(source/'motion.npz')==n['original_sha256']
        assert digest(folder/'native-poses.npz')==n['native_trajectory_sha256']
        model=mj.MjModel.from_xml_path(str(xml))
        data=mj.MjData(model)
        ids=[model.body('body_'+name).id for name in BODIES]
        mj.mj_kinematics(model,data)
        rests.append(data.xpos[ids].copy())
        heads.append(model.body('body_head').pos.copy())
        neutral=info['head_calibration_chest_local']
        times,target=reference(model,motion,hz)
        target[:,13]=calibrated_head(model,target,neutral)
        with np.load(folder/'native-poses.npz') as states:
            idx=np.rint(times/model.opt.timestep).astype(int)
            np.testing.assert_allclose(times,states['time_s'][idx],atol=1e-9)
            poses=states['qpos'][idx]
        actual=np.empty_like(target)
        for i,pose in enumerate(poses):
            data.qpos[:]=pose
            mj.mj_kinematics(model,data)
            actual[i]=data.xpos[ids]
        actual[:,:,2]-=info['installation_vertical_shift_m']
        peak_mm=1000*np.linalg.norm(actual-target,axis=2).max()
        assert peak_mm<=10*n['max_source_error_cm']+1e-5
        actuals.append(actual)
        parents.append(dict(build=build,trial=n['trial'],rig_sha256=n['physics_sha256'],
                            native_sha256=n['native_trajectory_sha256'],previous_peak_on_generator_clock_mm=float(peak_mm)))
    # A single normalized root displacement is shared across builds by construction.
    # Two endpoint residuals per rig bound the disagreement for any time interval.
    # Each non-rigid source link also shares a unit direction across builds.
    leg=[4,5,7,8]
    lengths=np.linalg.norm(np.array(rests)[:,1:]-np.array(rests)[:,PARENTS[1:]],axis=2)
    legs=lengths[:,np.array(leg)-1].sum(axis=1)
    for a,b in combinations(range(len(builds)),2):
        delta=actuals[a][:,0]/legs[a]-actuals[b][:,0]/legs[b]
        distances=squareform(pdist(delta))
        i,j=np.unravel_index(distances.argmax(),distances.shape)
        root=distances[i,j]/(2*(1/legs[a]+1/legs[b]))
        best=dict(mm=float(1000*root),term='pelvis displacement',times_s=[float(times[i]),float(times[j])])
        for joint in (4,5,6,7,8,10,11,16,17,18,19):
            parent=PARENTS[joint]
            la,lb=lengths[[a,b],joint-1]
            v=(actuals[a][:,joint]-actuals[a][:,parent])/la-(actuals[b][:,joint]-actuals[b][:,parent])/lb
            bound=np.linalg.norm(v,axis=1)/(2*(1/la+1/lb))
            k=bound.argmax()
            if 1000*bound[k]>best['mm']:
                best=dict(mm=float(1000*bound[k]),term=f'{BODIES[parent]} to {BODIES[joint]}',times_s=[float(times[k])])
        checks.append(dict(builds=[builds[a],builds[b]],strongest_bound=best))
    out=bank/'physics'/('contact-feedback-'+source.name if contact_source else 'family-feedback')
    if development_rig:
        out=out.with_name(out.name+'-'+development_rig)
    out.mkdir(exist_ok=True,parents=True)
    path=out/'goals.npz'
    extra=dict(source_sha256=digest(source/'motion.npz'),stance=source.parent.name.split('-')[0]) if contact_source else {}
    if development_rig:
        extra['development_rig']=development_rig
    np.savez_compressed(path,builds=builds,time_s=times,goal=actuals,rest=rests,head=heads,neutral=neutral,**extra)
    result=dict(source=str(source.relative_to(HERE)),source_sha256=digest(source/'motion.npz'),goals_sha256=digest(path),
                selection="Smallest worst native source error among development clips that passed prepared physics on all three bodies.",
                parents=parents,bounds=checks,
                interpretation="Necessary error for any one registered source matching these saved executions. A different motor plan can change the bound.")
    if contact_source:
        result.update(selection="Measured executions passing action, joint limits, support and collision checks. Generator fidelity is scored separately.",
                      comparison_sha256=digest(comparison),excluded_builds=sorted(set(requested_builds)-set(builds)),
                      parent_source_admitted={b:rows[b]['original_pass'] for b in builds})
    (out/'lineage.json').write_text(json.dumps(result,indent=2)+'\n')
    print(checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('--comparison',type=Path)
    p.add_argument('--contact-source',type=Path)
    p.add_argument('--development-rig',choices=('mri-small','mri-baseline','mri-large'))
    a=p.parse_args()
    make(a.bank.resolve(),a.comparison,a.contact_source,a.development_rig)
