"""Bound the error of one registered source against two fixed rig trajectories using entire joint chains."""
import argparse
from itertools import combinations, combinations_with_replacement
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.distance import cdist

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES, PARENTS, calibrated_head, chest_axes, reference


def chain_bounds(rest,goals,times,*,common_head=False):
    # A common source gives both rigs the same direction along flexible links.
    # Rigid links receive the same rotation of their individual rest offsets.
    # Include the head only if the same chest axes and calibration rotate its rest offset.
    parents=np.array(PARENTS)
    offsets=rest[:,1:]-rest[:,parents[1:]]
    lengths=np.linalg.norm(offsets,axis=-1)
    ratio=lengths[1]/lengths[0]
    legs=np.array([4,5,7,8])-1
    root_scale=lengths[1,legs].sum()/lengths[0,legs].sum()
    coeff=np.zeros((len(parents),len(parents)))
    coeff[0,0]=root_scale
    slack=np.zeros(len(parents))
    for j,p in enumerate(parents[1:],1):
        coeff[j]=coeff[p]
        coeff[j,j]+=ratio[j-1]
        coeff[j,p]-=ratio[j-1]
        slack[j]=slack[p]
        if j in (1,2,3,9,12,14,15) or (j==13 and common_head):
            slack[j]+=np.linalg.norm(offsets[1,j-1]-ratio[j-1]*offsets[0,j-1])
    # Each residual must be the same constant translation, up to the rigid-link slack.
    residual=goals[1]-np.einsum('ji,tik->tjk',coeff,goals[0])
    best=dict(lower_mm=0.)
    def witness(value,i,j,k,l,kind):
        nonlocal best
        if value*1000>best['lower_mm']:
            best=dict(lower_mm=float(1000*value),kind=kind,
                      joints=[BODIES[j],BODIES[l]],times_s=[float(times[i]),float(times[k])])
    eligible=[j for j in range(len(parents)) if j!=13 or common_head]
    # The reference registers both toe midpoints to their neutral-rig positions
    # at frame zero. Use those exact points to eliminate the unknown translation.
    toe=np.zeros(len(parents))
    toe[[10,11]]=.5
    mid=toe@coeff
    q=mid[10]+mid[11]
    remainder=mid-q*toe
    origin=toe@rest[1]-q*(toe@rest[0])-remainder@goals[0,0]
    for j in eligible:
        distance=np.linalg.norm(residual[:,j]-origin,axis=1)-slack[j]-toe@slack
        denominator=np.full(len(times),1+abs(coeff[j]).sum()+abs(remainder).sum())
        denominator[0]=1+abs(coeff[j]-remainder).sum()
        bound=distance/denominator
        i=int(bound.argmax())
        witness(bound[i],i,j,0,10,'initial toe midpoint')
    for j,l in combinations_with_replacement(eligible,2):
        common=slack[j]+slack[l]
        dist=cdist(residual[:,j],residual[:,l])
        if j!=l:
            # At the same instant, shared joint errors cancel before applying the norm bound.
            tick=int(dist.diagonal().argmax())
            witness((dist[tick,tick]-common)/(2+abs(coeff[j]-coeff[l]).sum()),tick,j,tick,l,'same instant')
        np.fill_diagonal(dist,-np.inf)
        i,k=np.unravel_index(dist.argmax(),dist.shape)
        witness((dist[i,k]-common)/(2+abs(coeff[[j,l]]).sum()),i,j,k,l,'two instants')
    return best


def check(feedback):
    feedback=feedback.resolve()
    lineage=read(feedback.parent/'lineage.json')
    assert digest(feedback)==lineage['goals_sha256']
    source=HERE/lineage['source']
    assert digest(source/'motion.npz')==lineage['source_sha256']
    with np.load(feedback) as z:
        builds=z['builds'].tolist()
        rest,goals,times=z['rest'],z['goal'],z['time_s']
        neutral=z['neutral']
        head=z['head']
    assert len(builds)==len(lineage['parents']) and len(builds)>=2
    registered=[]
    with np.load(source/'motion.npz') as z:
        raw=z['positions_y_up']
    for name,row in zip(builds,lineage['parents'],strict=True):
        trial=HERE/row['trial']
        model_path=Path(read(trial/'report.json')['rig'])/'actuated_model.xml'
        assert name==row['build'] and digest(model_path)==row['rig_sha256']
        model=mj.MjModel.from_xml_path(str(model_path))
        keys,target=reference(model,raw,read(source/'generation.json')['fps'])
        np.testing.assert_array_equal(times,keys)
        target[:,13]=calibrated_head(model,target,neutral)
        registered.append(target)
    checks=[]
    registered=np.array(registered)
    axes=chest_axes(rest)
    for a,b in combinations(range(len(builds)),2):
        pair=[a,b]
        # The source supplies a single neck-to-head direction to both rigs.
        # Identical neutral chest frames imply identical chest-local head swings.
        common=np.array_equal(axes[a],axes[b]) and np.allclose(rest[pair,13]-rest[pair,12],head[pair],atol=1e-14,rtol=0)
        control=chain_bounds(rest[pair],registered[pair],times,common_head=common)
        assert control['lower_mm']<.001,control
        witness=chain_bounds(rest[pair],goals[pair],times,common_head=common)
        checks.append(dict(builds=[builds[a],builds[b]],includes_head=bool(common),
                           common_source_check=control,measured_witness=witness))
    witness=max(checks,key=lambda r:r['measured_witness']['lower_mm'])
    result=dict(goals_sha256=lineage['goals_sha256'],pairs=checks,
                excludes_strict_10mm=witness['measured_witness']['lower_mm']>=10,
                assumption='Same once-registered source, fixed measured executions, exact neutral toe-midpoint registration.')
    (feedback.parent/'chain-bounds.json').write_text(json.dumps(result,indent=2)+'\n')
    print([(r['builds'],r['measured_witness']) for r in checks])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('feedback',type=Path)
    check(p.parse_args().feedback)
