"""Rotate the existing oblique camera 15 degrees about the stage vertical."""
import bpy, json, math, sys
from pathlib import Path
from mathutils import Matrix
o=Path(sys.argv[-1]);scene=bpy.context.scene;cam=scene.camera
cam.matrix_world=Matrix.Rotation(math.radians(15),4,'Z') @ cam.matrix_world
bpy.context.view_layer.update()
projection=cam.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=320,y=320)
(o/'oblique-camera.json').write_text(json.dumps(dict(projection=list(map(list,projection)),world_to_camera=list(map(list,cam.matrix_world.inverted())),resolution=[320,320])))
bpy.ops.wm.save_as_mainfile(filepath=str(o/'oblique.blend'))
