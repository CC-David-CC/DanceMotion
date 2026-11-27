"""Pair the checked-controller trials by written prompt, sample slot, rig and shoe path."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from dip_direction_physics import test
from dip_guided_balance import read
from dip_physics import qualified_rigs
from omni_alignment import HERE
from omni_replay_guides import digest


def source_shift(row,protocol):
    src=HERE/row['source']
    assert digest(src/'motion.npz')==row['source_sha256']
    side=int(protocol['support']=='right')
    with np.load(src/'motion.npz') as z:
        pose=z['positions_y_up']
    fps=read(src/'generation.json')['fps']
    clock=np.arange(len(pose))/fps
    interval=(clock>=protocol['transfer_s'][1])&(clock<protocol['lift_s'][0])
    assert interval.any()
    feet=pose[:,7:9,:][:,:,[0,2]]
    shift=feet[0,side]-feet[0].mean(axis=0)
    span=np.linalg.norm(shift)
    assert span>0
    upper=pose[:,[0,9,15],:][:,:,[0,2]]-feet[:,side,None]
    projections=(upper-upper[:1])@(shift/span)
    return dict(stance_shift_fraction=(projections[interval].mean(axis=0)/span).tolist(),
                initial_half_stance_m=float(span),interval_s=clock[interval].tolist())


def compare(folder,matrix):
    protocol=read(folder/'protocol.json')
    control=folder.parent/'foot-paths'
    assert digest(control/'protocol.json')==protocol['control_protocol_sha256']
    rigs=qualified_rigs(matrix)
    sets=[read(root/'direction-screens.json') for root in (control,folder)]
    for data,root in zip(sets,(control,folder),strict=True):
        assert data['protocol_sha256']==digest(root/'protocol.json')
    by_slot=[{(r['direction'],r['slot']):r for r in d['rows']} for d in sets]
    assert by_slot[0].keys()==by_slot[1].keys()
    shifts=[]; jobs=[]; selected=[]
    for key,new in by_slot[1].items():
        old=by_slot[0][key]
        first,second=[read(HERE/r['source']/'generation.json') for r in (old,new)]
        for field in ('seed','batch_index','batch_size','prompt','block_prompts','encoder_files','checkpoint_sha256','steps','fps'):
            assert first[field]==second[field]
        shifts.append(dict(direction=key[0],slot=key[1],control=source_shift(old,protocol),
                           updated=source_shift(new,protocol),control_qualifies=old['candidate'],updated_qualifies=new['candidate']))
    for name in protocol['prompts']:
        candidates=[r for r in sets[1]['rows'] if r['direction']==name and r['candidate']]
        if not candidates:
            continue
        best=min(candidates,key=lambda r:(-round(r['joint_direction_hold_s'],8),r['slot']))
        old=by_slot[0][name,best['slot']]
        selected.append(dict(direction=name,slot=best['slot'],control=old['source'],updated=best['source']))
        for r in (old,best):
            jobs.extend((HERE/r['source'],name,build,rig,protocol,False) for build,rig in rigs.items())
    plan=dict(protocol_sha256=digest(folder/'protocol.json'),matrix_sha256=digest(matrix),
              source_screen_sha256=[digest(root/'direction-screens.json') for root in (control,folder)],
              order_of_landmarks=['pelvis','chest','head'],source_shifts=shifts,selected=selected)
    (folder/'comparison-inputs.json').write_text(json.dumps(plan,indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(partial(test,check_start=True,output_name='matched-shift-trials'),jobs))
    assert len(rows)==6*len(selected)
    for r in rows:
        if 'native' in r:
            assert r['qualified_start'] and r['native']['native_states']==20001
            assert r['native']['original_sha256']==r['source_sha256']
    (folder/'comparison-results.json').write_text(json.dumps(dict(inputs_sha256=digest(folder/'comparison-inputs.json'),rows=rows),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('matrix',type=Path)
    args=parser.parse_args()
    compare(args.folder.resolve(),args.matrix)
