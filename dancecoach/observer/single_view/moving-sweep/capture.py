import bpy, json, math, sys
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
out=Path(sys.argv[-1])
scene=bpy.context.scene
cam=scene.camera
records=[]
for frame in range(1,scene.frame_end+1):
    scene.frame_set(frame)
    degrees=-10-40*(frame-1)/(scene.frame_end-1)
    angle=math.radians(degrees)
    cam.location=(4*math.sin(angle),4*math.cos(angle),1.1)
    cam.rotation_euler=(Vector((0,0,1))-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.keyframe_insert(data_path='location',frame=frame)
    cam.keyframe_insert(data_path='rotation_euler',frame=frame)
    bpy.context.view_layer.update()
    points=[world_to_camera_view(scene,cam,bpy.data.objects[f'joint_{i:02}'].matrix_world.translation) for i in (16,17,20,21)]
    records.append(dict(frame=frame,azimuth_deg=degrees,world_from_camera=list(map(list,cam.matrix_world)),pixels=[[320*p.x,320*(1-p.y)] for p in points]))
(out/'camera-and-labels.json').write_text(json.dumps(records))
scene.frame_set(1)
