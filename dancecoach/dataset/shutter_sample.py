"""Render a temporally sampled rolling-shutter variant from a clean capture record."""
import hashlib
import json
import math
import sys
import tempfile
import subprocess
from pathlib import Path

import bpy
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_path import place

path, frame_arg = sys.argv[sys.argv.index('--')+1:]
path = Path(path)
frame = int(frame_arg)
record = json.loads(path.read_text())
sample = next(s for s in record['samples'] if s['frame']==frame)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert digest(Path(bpy.data.filepath)) == record['source_blend_sha256']
assert digest(path.parent/sample['filename']) == sample['sha256']
design = record['design']
scene = bpy.context.scene
cam = scene.camera
fps = scene.render.fps
assert fps == design['capture_hz']
width,height = design['resolution_px']
scene.render.resolution_x,scene.render.resolution_y = width,height
scene.render.resolution_percentage = 100
cam.data.sensor_fit = 'HORIZONTAL'
cam.data.sensor_width = design['sensor_width_mm']
cam.data.lens = design['focal_length_mm']
for key in ('floor_z_m','ceiling_height_m'):
    bpy.ops.mesh.primitive_plane_add(size=1)
    plane = bpy.context.object
    plane.color = (0.25,0.25,0.25,1)
    plane.dimensions = (design['room_width_m'],design['room_length_m'],0)
    plane.location.z = design[key]

def capture(t, file):
    position = 1+t*fps
    assert scene.frame_start <= position <= scene.frame_end
    scene.frame_set(math.floor(position),subframe=position%1)
    place(cam, design, t)
    bpy.context.view_layer.update()
    scene.render.filepath = str(file)
    bpy.ops.render.render(write_still=True)
    return list(map(list,cam.matrix_world.inverted()))

out = path.parent/'shutter'
out.mkdir(exist_ok=True)
exposure = design['exposure_ms']/1000
readout = design['rolling_shutter_readout_ms']/1000
bands = []
with tempfile.TemporaryDirectory() as tmp:
    for band, (start,end) in enumerate(zip(np.linspace(0,height,9,dtype=int)[:-1],np.linspace(0,height,9,dtype=int)[1:])):
        center = sample['video_s'] + (((start+end)/2)/height-.5)*readout
        shots = []
        for index, offset in enumerate((-1/3,0,1/3)):
            t = center+offset*exposure
            matrix = capture(t,Path(tmp)/f'{band}-{index}.png')
            shots.append(dict(video_s=t,world_to_camera=matrix))
        bands.append(dict(top=int(start),bottom_exclusive=int(end),exposure_center_s=center,samples=shots))
    subprocess.run(['/usr/bin/python3',str(Path(__file__).with_name('integrate_bands.py')),tmp,str(out/sample['filename'])],check=True)
report = dict(method='Eight top-to-bottom bands; three equal-weight exposure midpoints per band in linearized rendered PNG colors; interpolated Blender poses.',
              anchor='video_s denotes the center-row exposure midpoint',source_sha256=sample['sha256'],
              output_sha256=digest(out/sample['filename']),exposure_ms=1000*exposure,readout_ms=1000*readout,bands=bands)
(out/f'frame-{frame:04}.json').write_text(json.dumps(report,indent=2)+'\n')
