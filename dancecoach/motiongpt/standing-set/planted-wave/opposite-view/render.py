"""Run in the saved oblique Blender scene; reflect its camera position and viewing direction across x=0."""
import bpy
import json
from pathlib import Path
from mathutils import Vector

out = Path(__file__).resolve().parent
scene = bpy.context.scene
cam = scene.camera
assert cam.name=='oblique' and cam.location.x==3 and scene.frame_end==457
direction = cam.matrix_world.to_quaternion() @ Vector((0,0,-1))
cam.location.x *= -1
direction.x *= -1
cam.rotation_euler = direction.to_track_quat('-Z','Y').to_euler()
bpy.context.view_layer.update()
projection = cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=320,y=320)
def matrix(m):
    return [list(row) for row in m]
(out/'camera.json').write_text(json.dumps(dict(projection=matrix(projection),world_to_camera=matrix(cam.matrix_world.inverted()),
                                             resolution=[320,320],ticks=list(range(4,457,10))))+'\n')
for tick in range(4,457,10):
    scene.frame_set(tick+1)
    scene.render.filepath=str(out/'rgb'/f'opposite-{tick:04}.png')
    bpy.ops.render.render(write_still=True)
