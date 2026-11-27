"""Exercise the chain-bound certificate with exact targets and known bounded measurement offsets."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_family_path_bounds import chain_bounds
from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import calibrated_head,chest_axes,reference


def check(bank,feedback):
    verified=read(bank/'model-replay.json')
    lineage=read(feedback.parent/'lineage.json')
    assert digest(feedback)==lineage['goals_sha256']
    with np.load(feedback) as z:
        rest,head,neutral=z['rest'],z['head'],z['neutral']
    axes=chest_axes(rest)
    models=[]
    for parent in lineage['parents']:
        rig=Path(read(HERE/parent['trial']/'report.json')['rig'])/'actuated_model.xml'
        assert digest(rig)==parent['rig_sha256']
        models.append(mj.MjModel.from_xml_path(str(rig)))
    rng=np.random.default_rng(261140087)
    errors=[]
    for r in verified['rows']:
        src=bank/r['clip']
        assert digest(src/'motion.npz')==r['sha256']
        with np.load(src/'motion.npz') as z:
            raw=z['positions_y_up']
        points=[]
        for model in models:
            t,target=reference(model,raw,read(src/'generation.json')['fps'])
            target[:,13]=calibrated_head(model,target,neutral)
            points.append(target)
        points=np.asarray(points)
        noise=rng.normal(size=points.shape)
        noise*=rng.uniform(0,.009,(len(models),len(t),points.shape[2],1))/np.linalg.norm(noise,axis=-1,keepdims=True)
        for a,b in combinations(range(len(models)),2):
            pair=[a,b]
            common=np.array_equal(axes[a],axes[b]) and np.allclose(rest[pair,13]-rest[pair,12],head[pair],atol=1e-14,rtol=0)
            exact=chain_bounds(rest[pair],points[pair],t,common_head=common)['lower_mm']
            noisy=chain_bounds(rest[pair],(points+noise)[pair],t,common_head=common)['lower_mm']
            actual=float(1000*np.linalg.norm(noise[pair],axis=-1).max())
            assert exact<.001 and noisy<=actual+.001
            errors.append(dict(source_sha256=r['sha256'],rig_indices=pair,exact_mm=exact,noisy_lower_mm=noisy,
                               known_feasible_mm=actual))
    result=dict(replay_sha256=digest(bank/'model-replay.json'),goals_sha256=digest(feedback),pairs=errors)
    (bank/'bound-check.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank',type=Path)
    parser.add_argument('feedback',type=Path)
    a=parser.parse_args()
    check(a.bank,a.feedback)
