import bpy, json, sys
from pathlib import Path
points=[]
for x in (0.75,-0.75):
    for y,z in ((-0.2,1.65),(0.12,1.0),(-0.1,0.35)):
        points.append([x,y,z])
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.025,location=(x,y,z))
        bpy.context.object.color=(1,0,1,1)
scene=bpy.context.scene
matrix=scene.camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=320,y=320)
Path(sys.argv[-1],'survey.json').write_text(json.dumps(dict(points=points,focal_px=160*matrix[0][0],principal_point=[159.5,159.5])))
