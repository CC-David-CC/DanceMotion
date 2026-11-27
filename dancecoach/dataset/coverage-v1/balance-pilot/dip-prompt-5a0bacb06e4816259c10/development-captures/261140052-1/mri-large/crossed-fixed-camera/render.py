"""Render the current room with the other capture's calibrated fixed camera."""
import json
import sys
from pathlib import Path

import bpy
import math
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

capture, other, export = map(Path, sys.argv[sys.argv.index('--')+1:])
with bpy.data.libraries.load(str(capture/other/(other.name+'.blend'))) as (src,dst):
    dst.objects=['Fixed']
cam=dst.objects[0]
scene=bpy.context.scene
scene.collection.objects.link(cam)
scene.camera=cam
rows=json.loads((capture/other/'capture-50hz.json').read_text())
world=json.loads((export.parent/'check-points.json').read_text())
export.mkdir(parents=True,exist_ok=True)
for row in rows:
    tick=row['tick']
    if row['camera']!='Fixed' or tick%10:
        continue
    scene.frame_set(tick+1)
    uv=[world_to_camera_view(scene,cam,Vector(p)) for p in world[tick//10]]
    pixels=[(384*v.x,288*(1-v.y)) for v in uv]
    assert max(math.dist(a,b) for a,b in zip(pixels,row['joints_px'],strict=True))<.002
    scene.render.filepath=str(export/f'{tick:04d}.png')
    bpy.ops.render.render(write_still=True)
