"""Compose two admitted balance performances and join each dancer's measured loads to the shared scene."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def compose(captures,folder,seed):
    pilot=Path(__file__).resolve().parent
    base=pilot.parent
    repo=pilot.parents[3]
    folder.mkdir(exist_ok=True,parents=True)
    design=[]
    traces=[]
    for capture in captures:
        meta=read(capture/'motion-check.json')
        physics=meta['physics']
        assert physics['original_pass'] and physics['native_trajectory_sha256']==digest(capture/'native-poses.npz')
        assert physics['original_sha256']==digest(capture/'motion.npz')
        assert meta['admission']['geometry_sha256']==digest(capture/'geometry.npz')
        stance=Path(physics['source']).parent.name
        with np.load(capture/'motion.npz') as motion:
            group=hashlib.sha256(motion['positions_y_up'].tobytes()).hexdigest()
        loads=capture/'camera-intervals.npz'
        if not loads.is_file():
            loads=pilot/physics['trial']/'balance-audit/500us-camera-intervals.npz'
        with np.load(loads) as archive:
            trace={k:archive[k] for k in ('time_start_s','time_end_s','shoe_sides','work_terms','work_J',
                   'shoe_normal_impulse_Ns','shoe_mean_normal_force_N','ground_impulse_world_Ns','delta_mechanical_energy_J')}
        with np.load(capture/'trajectory.npz') as native:
            time=native['time_s']
            np.testing.assert_array_equal(time[:-1],trace['time_start_s'])
            np.testing.assert_array_equal(time[1:],trace['time_end_s'])
            np.testing.assert_allclose(native['load_N'][:,:2].reshape(len(time)-1,40,2).mean(axis=1),
                                       trace['shoe_mean_normal_force_N'],atol=1e-8,rtol=0)
        traces.append(trace)
        design.append(dict(shard=capture.name,capture_directory=os.path.relpath(capture,folder),
                           split='development',group=group,split_group=meta['split_group'],source=physics['source'],
                           controller_trial=physics['trial'],build=physics['build'],skill=stance+' balance',
                           source_sha256=physics['original_sha256'],native_sha256=physics['native_trajectory_sha256'],
                           camera_intervals_sha256=digest(loads)))
    if len({r['shard'] for r in design})!=2:
        raise ValueError('Each source needs a distinct capture directory name for the group packer')
    sources=folder/'sources.json'
    settings=dict(sources=design,layout_seed=seed)
    protocol=folder/'protocol.json'
    if protocol.exists() and read(protocol)!=settings:
        raise ValueError('A different source pair or layout already occupies this group directory')
    protocol.write_text(json.dumps(settings,indent=2)+'\n')
    sources.write_text(json.dumps(design,indent=2)+'\n')
    for room in ('studio','rehearsal'):
        if not (folder/room/'scene.json').exists():
            with (folder/(room+'.log')).open('w') as log:
                subprocess.run(['blender','-b','--python-use-system-env','-t','3','--python-exit-code','1','-P',
                                base/'compose_group.py','--','--cuda','--layout-seed',str(seed),*captures,folder,room],
                               env=dict(os.environ,PYTHONPATH=str(repo/'.venv/lib/python3.14/site-packages')),
                               cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
    subprocess.run([sys.executable,base/'pack_group.py',folder,sources],check=True)
    record=read(folder/'group-check.json')
    with np.load(folder/'training.npz') as pack:
        times=pack['time_s']
        subjects=pack['subjects']
        assert subjects.tolist()==[r['id'] for r in record['subjects']]
        for subject,src in zip(record['subjects'],design,strict=True):
            assert subject['controller_trial']==src['controller_trial'] and subject['complete_source_interval']
        coverage=[]
        for room in pack['rooms'].tolist():
            with np.load(folder/room/'observations.npz') as obs:
                cv=obs['cv']
                centers=-np.einsum('tcij,tci->tcj',cv[:,:,:3,:3],cv[:,:,:3,3])
                pelvis=obs['xyz'][:,:,pack['joint_names'].tolist().index('pelvis')]
                distance=np.linalg.norm(centers[:,:,None]-pelvis[:,None],axis=-1)
                k=obs['K']
                # Sum the two principal-point-to-sensor-edge angles for each exposure.
                hfov=np.rad2deg(np.arctan(k[:,:,0,2]/k[:,:,0,0])+np.arctan((384-k[:,:,0,2])/k[:,:,0,0]))
                vfov=np.rad2deg(np.arctan(k[:,:,1,2]/k[:,:,1,1])+np.arctan((288-k[:,:,1,2])/k[:,:,1,1]))
                def extent(values):
                    return [float(values.min()),float(values.max())]
                for c,name in enumerate(obs['cameras'].tolist()):
                    cls=obs['first_surface_class'][:,c]
                    coverage.append(dict(room=room,camera=name,center_height_m=extent(centers[:,c,2]),
                        horizontal_fov_deg=extent(hfov[:,c]),vertical_fov_deg=extent(vfov[:,c]),
                        center_to_pelvis_m={s:extent(distance[:,c,i]) for i,s in enumerate(subjects)},
                        in_frame_and_clipped_valid=int((cls!=0).sum()),other_dancer_first=int((cls==3).sum())))
    combined=dict(subjects=subjects)
    for field in traces[0]:
        if field in ('time_start_s','time_end_s','shoe_sides','work_terms'):
            np.testing.assert_array_equal(traces[0][field],traces[1][field])
            combined[field]=traces[0][field]
        else:
            combined[field]=np.stack([z[field] for z in traces],axis=1)
    np.testing.assert_array_equal(times[:-1],combined['time_start_s'])
    np.testing.assert_array_equal(times[1:],combined['time_end_s'])
    intervals=folder/'camera-intervals.npz'
    np.savez_compressed(intervals,**combined)
    record.update(physics_intervals_sha256=digest(intervals),shared_exposures=len(times),
                  capture_host=os.uname().nodename,camera_coverage=coverage,
                  composition='Two independently actuated replays with constant horizontal translations.')
    (folder/'group-check.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record['rooms'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path)
    p.add_argument('second',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--layout-seed',required=True,type=int)
    a=p.parse_args()
    compose([a.first.resolve(),a.second.resolve()],a.folder.resolve(),a.layout_seed)
