"""Project the same actuated arm through every bank path with Blender camera transforms.

Run with blender -b -P dancecoach/dataset/measure_raise_camera_bank.py from the repository root.
"""
import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from camera_path import place

source = here.parent / 'motiongpt/standing-set/candidates/raise-right-261125471/standing-controller-50hz-d450-world-arms2x/motion.npz'
bank = here / 'camera-bank.jsonl'
dest = here / 'raise-471-projections'
dest.mkdir(exist_ok=True)
designs = list(map(json.loads, bank.read_text().splitlines()))
with np.load(source) as motion:
    arm = motion['positions_y_up'][:, [17, 19, 21]][:, :, [0, 2, 1]] * [1, -1, 1]
    times = motion['time_s'] - motion['time_s'][0]
assert np.allclose(np.diff(times), .02)
length = np.linalg.norm(np.diff(arm, axis=1), axis=2).sum(axis=1)
height_3d = (arm[:, 2, 2] - arm[:, 0, 2]) / length
peak = int(np.argmax(height_3d))
scene = bpy.context.scene
camera = scene.camera
camera.data.sensor_fit = 'HORIZONTAL'
pixels = np.empty((len(designs), len(times), 3, 2), np.float32)
rows = []
max_check_error = 0.
for k, design in enumerate(designs):
    w, h = design['resolution_px']
    scene.render.resolution_x, scene.render.resolution_y = w, h
    camera.data.sensor_width = design['sensor_width_mm']
    camera.data.lens = design['focal_length_mm']
    projection = np.array(camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=w, y=h))
    sample_times = [0.] if design['path']=='stationary' else times
    rotations, origins = [], []
    for t in sample_times:
        place(camera, design, t)
        rotations.append(np.array(camera.rotation_euler.to_matrix()))
        origins.append(tuple(camera.location))
    view = (arm - np.asarray(origins)[:, None, :]) @ np.asarray(rotations)
    clip = view @ projection[:, :3].T + projection[:, 3]
    uv = (1 + clip[:, :, :2] / clip[:, :, 3:] * [1, -1]) * [w/2, h/2]
    pixels[k] = uv
    if k % 100 == 0 or k % 100 == 1:
        place(camera, design, times[peak])
        bpy.context.view_layer.update()
        for j, point in enumerate(arm[peak]):
            ndc = world_to_camera_view(scene, camera, Vector(point))
            max_check_error = max(max_check_error, np.linalg.norm(uv[peak,j]-[ndc.x*w,(1-ndc.y)*h]))
    inside = ((clip[:,:,3]>0) & (uv[:,:,0]>=0) & (uv[:,:,0]<w) & (uv[:,:,1]>=0) & (uv[:,:,1]<h)).all(axis=1)
    projected_length = np.linalg.norm(np.diff(uv,axis=1),axis=2).sum(axis=1)
    height = (uv[:,0,1]-uv[:,2,1])/projected_length
    apparent = int(np.argmax(np.where(inside,height,-np.inf))) if inside.any() else None
    rows.append(dict(camera=design['id'], path=design['path'], in_frame_samples=int(inside.sum()),
                     height_at_world_peak=float(height[peak]) if inside[peak] else None,
                     highest_in_frame_sample=apparent))
assert max_check_error < .01, max_check_error
np.savez_compressed(dest/'arm-projections.npz', pixels=pixels, video_s=times, world_arm_xyz_m=arm,
                    camera_ids=np.array([d['id'] for d in designs]))
visible = [r['height_at_world_peak'] for r in rows if r['height_at_world_peak'] is not None]
report = dict(source=str(source.relative_to(here.parent)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              bank_sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),camera_count=len(rows),samples_per_camera=len(times),
              frame_index_origin=0,joint_order=['right shoulder','right elbow','right wrist'],
              units='Signed wrist height above shoulder divided by upper arm plus forearm length, in the corresponding coordinate frame.',
              visibility='All three projected joints in frame and in front of camera. Occlusion untested.',
              world_peak_frame=peak,world_peak_video_s=float(times[peak]),world_peak_height=float(height_3d[peak]),
              in_frame_at_world_peak=len(visible),below_shoulder_at_world_peak=sum(x<0 for x in visible),
              projected_height_percentiles=dict(zip(['p05','median','p95'],np.percentile(visible,[5,50,95]).tolist())),
              max_blender_crosscheck_px=float(max_check_error), cameras=rows)
(dest/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='cameras'})
