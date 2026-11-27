import bpy, json, math, sys
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
out=Path(sys.argv[-1]).resolve()
s=bpy.context.scene
cam=s.camera
degrees=float(sys.argv[-2])
angle=math.radians(degrees)
cam.location=(4*math.sin(angle),4*math.cos(angle),1.1)
cam.rotation_euler=(Vector((0,0,1))-cam.location).to_track_quat('-Z','Y').to_euler()
pixels=[]
for frame in range(1,s.frame_end+1):
    s.frame_set(frame)
    points=[world_to_camera_view(s,cam,bpy.data.objects[f'joint_{idx:02}'].matrix_world.translation) for idx in [16,17,20,21]]
    pixels.append([[320*p.x,320*(1-p.y)] for p in points])
(out/'labels.json').write_text(json.dumps(dict(azimuth_deg=degrees,world_from_camera=list(map(list,cam.matrix_world)),pixels=pixels)))
