"""Verify the packaged motion capture and assemble its public five-view inspector."""
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[3]/'DanceMotion-Kimodo-Pilot'))
from run import verify_camera_records
from dm_common import json_read,json_write

folder=here/'scenes/walk_turn_n01'
renders=folder/'renders'
scene=json_read(folder/'scene.json')
report=json_read(renders/'render_report.json')
with np.load(folder/'motion.npz') as motion:
    xyz=motion['joint_positions_world']
    time=motion['timestamps_s']
check=verify_camera_records(folder,scene,xyz,time,report)
# Alter a copy of a real pixel annotation while keeping its expected shape.
with tempfile.TemporaryDirectory() as tmp:
    copy=Path(tmp)
    shutil.copytree(renders,copy/'renders')
    path=copy/'renders/annotations_fixed_NE.npz'
    with np.load(path) as data:
        values=dict(data)
    values['uv_px'][0,0,0,0]+=4
    np.savez_compressed(path,**values)
    try:
        verify_camera_records(copy,scene,xyz,time,report)
    except ValueError as exc:
        assert 'projections disagree' in str(exc)
    else:
        raise AssertionError('Pixel corruption passed')
check.update(corruption_rejected_px=4,joint_observations=report['joint_projection_records'],
             first_surface_counts=report['first_surface_counts'])
json_write(here/'capture-check.json',check)
site=here.parents[2]/'site/6/walk-turn'
site.mkdir(exist_ok=True)
shutil.copytree(renders/'rgb',site/'rgb',dirs_exist_ok=True)
cameras=json_read(renders/'cameras.json')['cameras']
samples=[]
for n,i in enumerate(scene['capture_indices']):
    views={}
    for camera,cal in cameras.items():
        with np.load(renders/f'annotations_{camera}.npz') as a:
            views[camera]=dict(src=f'rgb/{camera}/{i:06d}.png',uv=a['uv_px'][n,0].round(3).tolist(),
                               camera_position_m=np.asarray(cal[n]['camera_to_world_blender'])[:3,3].round(3).tolist())
    samples.append(dict(frame=i,time_s=time[i],root_xyz_m=xyz[i,0,0].round(3).tolist(),views=views))
json_write(site/'samples.json',dict(samples=samples,parents=json_read(folder/'skeleton.json')['parents']))
events_path=site.parent/'events.json'
events=json_read(events_path)
session='Packaged Kimodo walk and right-turn example'
events['events']=[e for e in events['events'] if e['session']!=session]
for start,end,prompt in zip((0,106),(106,226),json_read(here/'meta.json')['texts']):
    root_path=xyz[start:end+1,0,0,:2]
    delta=root_path[-1]-root_path[0]
    events['events'].append(dict(id=f'walk-turn-{start}',session=session,label=prompt,video='walk-turn/',
        frame=end,start_s=time[start],end_s=time[end],subject='dancer_001',
        source='Packaged SOMA30 example 02, seed 42, 30 Hz kinematic reference, synchronized Blender capture',
        horizontal_path_length_m=round(float(np.linalg.norm(np.diff(root_path,axis=0),axis=1).sum()),3),
        net_heading_degrees=round(float(np.rad2deg(np.arctan2(delta[1],delta[0]))),2),
        method='Net heading of horizontal pelvis travel, counterclockwise from world +X. Path length sums all sampled horizontal displacements.'))
json_write(events_path,events)
