"""Render the actuated 50 Hz wave with a constant-radius moving companion camera."""
import bpy
import json
import math
import sys
from mathutils import Vector
from pathlib import Path

out=Path(__file__).resolve().parent
if '--markers' in sys.argv:
    out=out/'markers'
    sys.path.insert(0,str(out))
    from add_boards import add_boards
    add_boards(out)
s=bpy.context.scene
cam=s.camera
assert cam.name=='oblique' and s.frame_end==457
projection=cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=320,y=320)
shots=[]
for t in range(s.frame_end):
    s.frame_set(t+1)
    degrees=-45-60*t/(s.frame_end-1)
    theta=math.radians(degrees)
    radius=math.sqrt(18)
    cam.location=(radius*math.sin(theta),radius*math.cos(theta),1.8)
    cam.rotation_euler=(Vector((0,0,1))-cam.location).to_track_quat('-Z','Y').to_euler()
    bpy.context.view_layer.update()
    shots.append(dict(tick=t,time_s=t/50,azimuth_deg=degrees,world_to_camera=[list(r) for r in cam.matrix_world.inverted()]))
    s.render.filepath=str(out/'rgb'/f'moving-{t:04}.png')
    bpy.ops.render.render(write_still=True)
(out/'camera.json').write_text(json.dumps(dict(resolution=[320,320],projection=[list(r) for r in projection],
                                             ticks=list(range(s.frame_end)),shots=shots))+'\n')
