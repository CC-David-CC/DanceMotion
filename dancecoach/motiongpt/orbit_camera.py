"""Animate the active Blender camera around stage Z and export per-frame calibration."""
import json
import math
from pathlib import Path
import sys
import bpy
from mathutils import Matrix

output = Path(sys.argv[sys.argv.index('--') + 1])
output.mkdir(exist_ok=True)
scene = bpy.context.scene
camera = scene.camera
base = camera.matrix_world.copy()
rate = scene.render.fps / scene.render.fps_base
projection = camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(), x=320, y=320)
samples = []
for frame in range(scene.frame_start, scene.frame_end + 1):
    phase = (frame-scene.frame_start)/(scene.frame_end-scene.frame_start)
    angle = math.radians(30)*math.sin(2*math.pi*phase)
    camera.matrix_world = Matrix.Rotation(angle,4,'Z') @ base
    camera.keyframe_insert(data_path='location', frame=frame)
    camera.keyframe_insert(data_path='rotation_euler', frame=frame)
for frame in range(scene.frame_start, scene.frame_end + 1):
    scene.frame_set(frame)
    samples.append(dict(video_s=(frame-scene.frame_start)/rate,
                        world_to_camera=list(map(list,camera.matrix_world.inverted()))))
(output/'camera.json').write_text(json.dumps(dict(resolution=[320,320], projection=list(map(list,projection)),
    motion='sinusoidal orbit about stage Z, +/-30 degrees, one cycle', samples=samples)))
scene.frame_set(scene.frame_start)
bpy.ops.wm.save_as_mainfile(filepath=str(output/'orbit.blend'))
