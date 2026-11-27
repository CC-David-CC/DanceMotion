"""Compare the same four initial DiP samples under small-body and three-body guidance."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_guided_balance import read
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import calibrated_head, reference


def compare(original,updated):
    family=original/'physics/family-feedback'
    old,new=[read(b/'request.json') for b in (original,updated)]
    assert new['family_reference_sha256']==digest(family/'goals.npz')
    assert {k:v for k,v in new.items() if k not in ('family_reference_sha256','rig_loss_bodies')}==old
    assert new['rig_loss_bodies']==3
    lineage=read(family/'lineage.json')
    with np.load(family/'goals.npz') as z:
        goals,clock,neutral=z['goal'],z['time_s'],z['neutral']
    rigs=[]
    for r in lineage['parents']:
        xml=Path(read(HERE/r['trial']/'report.json')['rig'])/'actuated_model.xml'
        assert digest(xml)==r['rig_sha256']
        rigs.append(mj.MjModel.from_xml_path(str(xml)))
    rows=[]
    for bank in (original,updated):
        replay=read(bank/'model-replay.json')
        assert replay['blocks']==5*old['samples']
        passing=set(read(bank/'screen.json')['candidates'])
        for item in replay['rows']:
            key=Path(item['clip'])
            f=bank/key/'motion.npz'
            assert digest(f)==item['sha256']
            a,b=[read(p/key/'generation.json') for p in (original,bank)]
            for field in ('checkpoint_sha256','config_sha256','block_prompts','prefix_sha256','stats','encoder_files','seed','batch_index','frames','fps'):
                assert a[field]==b[field]
            with np.load(original/key/'motion.npz') as start,np.load(f) as raw:
                np.testing.assert_array_equal(start['final_step_latents'][0,0],raw['final_step_latents'][0,0])
                data=raw['positions_y_up']
            metrics={}
            for rig,r,goal in zip(rigs,lineage['parents'],goals,strict=True):
                t,world=reference(rig,data,b['fps'])
                np.testing.assert_allclose(t,clock)
                world[:,13]=calibrated_head(rig,world,neutral)
                err=1000*np.linalg.norm(world-goal,axis=2)
                metrics[r['build']]=dict(peak_mm=float(err.max()),rms_mm=float(np.sqrt((err**2).mean())))
            rows.append(dict(bank=bank.name,clip=key.name,source_pass=str((bank/key).relative_to(HERE)) in passing,
                             source_sha256=digest(f),fit_to_previous_executions=metrics))
    report=dict(previous=original.name,updated=updated.name,parent_of_feedback=lineage['source'],
                measured_goals_sha256=new['family_reference_sha256'],source_rows=rows)
    (updated/'matched-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    for r in rows:
        print(r['bank'],r['clip'],r['source_pass'],[round(m['peak_mm'],2) for m in r['fit_to_previous_executions'].values()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('original',type=Path)
    p.add_argument('updated',type=Path)
    a=p.parse_args()
    compare(a.original.resolve(),a.updated.resolve())
