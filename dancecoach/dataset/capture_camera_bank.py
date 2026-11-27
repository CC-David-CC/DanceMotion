"""Render sampled camera-bank views of an existing 50 Hz performance in Blender."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_path import place

parser = argparse.ArgumentParser()
parser.add_argument("bank", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("camera_ids", nargs="+")
parser.add_argument("--frames", type=int, nargs="+", required=True)
parser.add_argument("--subframe", type=float, default=0, help="Fractional animation-frame offset for this camera stream.")
args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
bank = {r["id"]:r for r in map(json.loads,args.bank.read_text().splitlines())}
scene = bpy.context.scene
camera = scene.camera
pelvis = scene.objects["joint_00"]
assert 0 <= args.subframe < 1 and all(scene.frame_start <= f + args.subframe <= scene.frame_end for f in args.frames)
surfaces = {}
for name in ("floor","ceiling"):
    bpy.ops.mesh.primitive_plane_add(size=1)
    surfaces[name] = bpy.context.object
    surfaces[name].color = (0.25,0.25,0.25,1)
source_hash = hashlib.sha256(Path(bpy.data.filepath).read_bytes()).hexdigest()
for camera_id in args.camera_ids:
    row = bank[camera_id]
    assert scene.render.fps == row["capture_hz"]
    dest = args.output/camera_id
    dest.mkdir(parents=True,exist_ok=True)
    for name,plane in surfaces.items():
        plane.dimensions = (row["room_width_m"],row["room_length_m"],0)
        plane.location.z = row["floor_z_m"] if name=="floor" else row["ceiling_height_m"]
    camera.data.sensor_fit = 'HORIZONTAL'
    camera.data.sensor_width = row["sensor_width_mm"]
    camera.data.lens = row["focal_length_mm"]
    width,height = row["resolution_px"]
    scene.render.resolution_x,scene.render.resolution_y = width,height
    scene.render.resolution_percentage = 100
    records = []
    for frame in args.frames:
        scene.frame_set(frame, subframe=args.subframe)
        time_s = (frame-1+args.subframe)/scene.render.fps
        place(camera, row, time_s)
        bpy.context.view_layer.update()
        projection = camera.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=width,y=height)
        fov = math.degrees(2*math.atan(1/projection[0][0]))
        assert abs(fov-row["horizontal_fov_deg"]) < 0.001
        filename = f"frame-{frame:04}.png"
        scene.render.filepath = str((dest/filename).resolve())
        bpy.ops.render.render(write_still=True)
        records.append(dict(frame=frame, video_s=time_s,subframe=args.subframe,simulation_s=(frame+args.subframe)/scene.render.fps,
            filename=filename, sha256=hashlib.sha256((dest/filename).read_bytes()).hexdigest(),
            camera_xyz_m=list(camera.location),pelvis_distance_m=(camera.location-pelvis.matrix_world.translation).length,
            floor_clearance_m=camera.location.z-surfaces["floor"].location.z,
            ceiling_clearance_m=surfaces["ceiling"].location.z-camera.location.z,
            world_to_camera=list(map(list,camera.matrix_world.inverted()))))
    (dest/'capture.json').write_text(json.dumps(dict(camera_id=camera_id,design=row,source_blend_sha256=source_hash,
        room_surfaces=['floor','ceiling'],sensor_effects_applied=[],render_engine=scene.render.engine,
        horizontal_fov_deg=fov,projection=list(map(list,projection)),samples=records),indent=2)+'\n')
