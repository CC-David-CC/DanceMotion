"""Measure forward feedback candidates against the guide and test the closest accepted source on three rigs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_direction_physics import measure_direction, test
from dip_direction_screen import source_direction
from dip_guided_balance import read
from dip_physics import qualified_rigs
from dip_repeat_balance import replay
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import calibrated_head, reference, sample


def rank(bank,control,protocol):
    n=control['native']
    trial=HERE/n['trial']
    info=read(trial/'report.json')
    xml=Path(info['rig'])/'actuated_model.xml'
    assert digest(xml)==n['physics_sha256'] and digest(trial/'native-poses.npz')==n['native_trajectory_sha256']
    m=mj.MjModel.from_xml_path(str(xml))
    with np.load(trial/'trajectory.npz') as z:
        t,actual=z['time_s'],z['actual']
    verified={str((bank/r['clip']).relative_to(HERE)):r['sha256'] for r in read(bank/'model-replay.json')['rows']}
    scores=[]
    for row in read(bank/'screen.json')['rows']:
        src=HERE/row['path']
        assert digest(src/'motion.npz')==verified[row['path']]==row['absolute']['sha256']
        meta=read(src/'generation.json')
        with np.load(src/'motion.npz') as raw:
            xyz=raw['positions_y_up']
        _,duration,span=source_direction(xyz,meta['fps'],'forward',row,protocol)
        keys,target=reference(m,xyz,meta['fps'])
        target[:,13]=calibrated_head(m,target,info['head_calibration_chest_local'])
        target[:,:,2]+=info['installation_vertical_shift_m']
        distance=np.linalg.norm(sample(keys,target,t)-actual,axis=2)
        scores.append(dict(source=row['path'],source_sha256=verified[row['path']],slot=meta['batch_index'],
                           in_direction_s=duration,interval_s=span,source_pass=bool(row['passes_both'] and duration>=protocol['min_direction_hold_seconds']),
                           peak_mm_against_prior_execution=float(distance.max()*1000)))
    return scores


def fresh(job):
    return test(job,check_start=True,output_name='fresh-checked-trials')


def main(folder,bank,matrix):
    control,=read(folder/'forward-feedback-parent.json')
    protocol=read(folder/'protocol.json')
    parent=control['native']
    rigs=qualified_rigs(matrix)
    assert parent['build']=='mri-small' and control['direction_pass']
    lineage=read((HERE/parent['source']).parents[1]/'physics'/('contact-feedback-'+Path(parent['source']).name+'-mri-small')/'lineage.json')
    assert read(bank/'request.json')['family_reference_sha256']==lineage['goals_sha256']
    scores=rank(bank,control,protocol)
    passing=sorted((s for s in scores if s['source_pass']),key=lambda r:(r['peak_mm_against_prior_execution'],r['slot']))
    record=dict(parent_native_sha256=parent['native_trajectory_sha256'],replay_sha256=digest(bank/'model-replay.json'),
                scores=scores,selected=None,rows=[])
    if passing:
        src=HERE/passing[0]['source']
        record['selected']=passing[0]['source']
        jobs=[(src,'forward',build,rig,protocol,False) for build,rig in rigs.items()]
        with ProcessPoolExecutor(max_workers=4) as pool:
            fitted=pool.submit(replay,(parent,.15,13.5,src,True,True))
            rows=list(pool.map(fresh,jobs))
            guided=fitted.result()
        guided.update(source=str(src.relative_to(HERE)),source_sha256=digest(src/'motion.npz'),rig_sha256=parent['physics_sha256'])
        measure_direction(guided,'forward',rigs[parent['build']],protocol)
        for row in rows:
            row['planner']='fresh'
        guided['planner']='source correction on prior small-rig motor plan'
        record['rows']=[*rows,guided]
    (bank/'forward-feedback-check.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','bank','matrix'):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    main(a.folder.resolve(),a.bank.resolve(),a.matrix)
