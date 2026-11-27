"""Try screened directional balances under the existing pressure-transfer controller on three rigs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dip_direction_screen import direction, score
from dip_guided_balance import read
from dip_physics import simulate
from omni_alignment import HERE
from omni_replay_guides import digest
from world_reference import BODIES


def measure_direction(result,direction_name,rig,protocol):
    n=result.get('native')
    result.update(direction=direction_name,direction_pass=False,admitted=False)
    if n:
        trial=HERE/n['trial']
        assert digest(trial/'native-poses.npz')==n['native_trajectory_sha256']
        model=mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
        data=mj.MjData(model)
        ids=[model.body('body_'+s).id for s in BODIES[:12]]
        with np.load(trial/'native-poses.npz') as trace:
            t=trace['time_s']
            xz=np.empty((len(t),len(ids),2))
            for i,q in enumerate(trace['qpos']):
                data.qpos[:]=q
                mj.mj_kinematics(model,data)
                xz[i]=data.xpos[ids,:2]
        side=int(protocol['support']=='right')
        swing=1-side
        leg=sum(np.linalg.norm(model.body('body_'+BODIES[j+swing]).pos) for j in (4,7))
        axes=direction(xz,side,leg)
        start,end=n['upright_clear_hold_s']
        duration,span=score(axes,direction_name,t,(t>=start)&(t<=end),protocol)
        matched=duration+1e-10>=protocol['min_direction_hold_seconds']
        result.update(direction_pass=matched,direction_interval_s=span,direction_duration_s=duration,
                      admitted=bool(n['original_pass'] and matched))


def test(job, *, check_start=False, output_name=None,minimize_start_peak=False):
    source,direction_name,build,rig,protocol,resume=job
    bank=source.parents[1]
    output=bank/(output_name or ('physics-checked-start' if check_start else 'physics'))
    decision=output/build/source.name/'direction-decision.json'
    if resume and decision.is_file():
        saved=read(decision)
        assert saved['source']==str(source.relative_to(HERE)) and saved['build']==build
        assert saved['direction']==direction_name and saved['source_sha256']==digest(source/'motion.npz')
        assert saved['rig_sha256']==digest(rig/'actuated_model.xml')
        return saved
    try:
        result=simulate((output,build,rig,source),check_start=check_start,minimize_start_peak=minimize_start_peak)
    except np.linalg.LinAlgError as exc:
        result=dict(source=str(source.relative_to(HERE)),build=build,source_sha256=digest(source/'motion.npz'),
                    rig_sha256=digest(rig/'actuated_model.xml'),rejection=f'Numerical solver failure: {exc}')
    measure_direction(result,direction_name,rig,protocol)
    decision.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('qualifying_matrix',type=Path)
    p.add_argument('--resume',action='store_true',help='Reuse completed decisions from the same frozen input queue')
    a=p.parse_args()
    protocol=read(a.folder/'protocol.json')
    checks=read(a.folder/'direction-screens.json')
    assert checks['protocol_sha256']==digest(a.folder/'protocol.json')
    rigs={}
    for r in read(a.qualifying_matrix):
        n=r['native']
        if n['original_pass']:
            rig=Path(read(HERE/n['trial']/'report.json')['rig'])
            assert digest(rig/'actuated_model.xml')==n['physics_sha256']
            rigs[n['build']]=rig
    assert set(rigs)=={'mri-small','mri-baseline','mri-large'}
    if a.resume:
        queue=read(a.folder/'native-queue.json')
        assert queue['source_screens_sha256']==digest(a.folder/'direction-screens.json')
        assert queue['comparison_sha256']==digest(a.qualifying_matrix)
        assert queue['rigs']=={build:digest(rig/'actuated_model.xml') for build,rig in rigs.items()}
    jobs=[]
    for row in checks['rows']:
        if row['candidate']:
            src=HERE/row['source']
            assert digest(src/'motion.npz')==row['source_sha256']
            jobs.extend((src,row['direction'],build,rig,protocol,a.resume) for build,rig in rigs.items())
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(test,jobs))
    out=dict(screen_sha256=digest(a.folder/'direction-screens.json'),trials=len(rows),
             admitted=sum(r['admitted'] for r in rows),rows=rows)
    (a.folder/'direction-physics.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['trials'],out['admitted'])
