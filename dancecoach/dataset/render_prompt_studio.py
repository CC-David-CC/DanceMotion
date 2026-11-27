"""Run in Blender. Store every physics pose and sample the cameras at 50 fps."""
import json
import math
import os
from pathlib import Path
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "DanceMotion-Kimodo-Pilot"))
from render_blender import calibrate, material, setup_world, sha256

folder = Path(sys.argv[-2])
room = sys.argv[-1]
dst = folder / room
dst.mkdir(exist_ok=True)
width, height = 384, 288
rehearsal = room == "rehearsal"
scene, fixed, _, _ = setup_world(dict(instances=[], width=width, height=height, fps=50,
                                      cameras=dict(fov_y_degrees=40 if rehearsal else 47),
                                      render_samples=4), {})
scene.cycles.use_denoising = True
if os.environ.get("DANCECOACH_CUDA") == "1":
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.refresh_devices()
    assert any(d.type == "CUDA" for d in prefs.devices)
    for device in prefs.devices:
        device.use = device.type == "CUDA"
    scene.cycles.device = "GPU"
scene.render.use_persistent_data = True
if rehearsal:
    for name, pos, size in (("Back wall", (0, 3, 1.6), (9, .12, 3.2)),
                            ("Barre", (0, 2.75, 1), (8, .08, .08))):
        bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
        obj = bpy.context.object
        obj.name = name
        obj.dimensions = size
        obj.data.materials.append(material(name, (.34, .47, .44, 1) if name=="Back wall" else (.55,.28,.12,1)))
with np.load(folder / "geometry.npz") as geo:
    vertices, faces, xyz, times = (geo[k] for k in ("vertices", "faces", "xyz", "time_s"))
mesh = bpy.data.meshes.new("Dancer skin")
mesh.from_pydata(vertices[0].tolist(), [], faces.tolist())
actor = bpy.data.objects.new("dancer_001", mesh)
scene.collection.objects.link(actor)
mesh.materials.append(material("Dancer", (.16, .44, .76, 1)))
actor.shape_key_add(name="Basis")
keys = mesh.shape_keys
keys.use_relative = False
for tick, verts in enumerate(vertices):
    key = actor.shape_key_add(name=f"tick_{tick}")
    key.data.foreach_set("co", verts.ravel())
    key.interpolation = "KEY_LINEAR"
    keys.eval_time = key.frame
    keys.keyframe_insert(data_path="eval_time", frame=tick+1)
scene.frame_end = len(times)
fixed.name = "Fixed"
moving = fixed.copy()
moving.data = fixed.data.copy()
moving.name = "Moving"
scene.collection.objects.link(moving)
moving.data.lens *= 1.12
extra = []
designs = [("Side", 1.08), ("RearDiagonal", 1.24)]
extended = "--eight" in sys.argv
sample_eight = "--sampled-eight" in sys.argv
if sample_eight and (not extended or "--path-seed" not in sys.argv):
    raise ValueError("Sampled eight-camera capture requires eight cameras and a path seed")
if extended:
    designs.extend([("LowDolly", .86), ("HighPan", 1.33), ("Handheld", 1.03), ("WideOrbit", .94)])
for name, focal_multiplier in designs:
    cam = fixed.copy()
    cam.data = fixed.data.copy()
    cam.name = name
    cam.data.lens *= focal_multiplier
    scene.collection.objects.link(cam)
    extra.append(cam)
mixed = "--mixed-rig" in sys.argv
training_orbits = "--training-orbits" in sys.argv or mixed
sampled_paths = []
camera_offsets = {}
if sample_eight:
    seed = int(sys.argv[sys.argv.index("--path-seed")+1])
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(rehearsal)]))
    for cam in [fixed, moving, *extra]:
        params = dict(yaw_rad=float(rng.uniform(-.55,.55)), distance_ratio=float(rng.uniform(.78,1.35)),
                      height_offset_m=float(rng.uniform(-.3,.35)), aim_height_offset_m=float(rng.uniform(-.2,.2)),
                      lens_ratio=float(rng.uniform(.76,1.36)))
        cam.data.lens *= params["lens_ratio"]
        camera_offsets[cam.name] = params
    if rehearsal:
        # A stationary studio divider partially conceals the dancer from some directions.
        bpy.ops.mesh.primitive_cube_add(size=1, location=(.42,-1.35,.72))
        panel = bpy.context.object
        panel.name = "Freestanding divider"
        panel.dimensions = (.6,.09,1.44)
        panel.data.materials.append(material(panel.name,(.52,.45,.36,1)))
    (dst/"camera-paths.json").write_text(json.dumps(dict(seed=seed,room=room,cameras=camera_offsets,
                                                        divider=rehearsal),indent=2))
if training_orbits and "--path-seed" in sys.argv:
    seed = int(sys.argv[sys.argv.index("--path-seed")+1])
    rng = np.random.default_rng(np.random.SeedSequence([seed,int(rehearsal)]))
    start = rng.uniform(-180,180)
    for i in range(4):
        sampled_paths.append(dict(start=start+90*i+rng.uniform(-18,18),
            arc=rng.uniform(80,225)*rng.choice([-1.,1.]),radius=rng.uniform(2.9,4.8),
            ellipse=rng.uniform(.78,1.08),height=rng.uniform(.42,2.45),
            drift=rng.uniform(.12,.42),phase=rng.uniform(0,2*math.pi),
            lens=rng.uniform(.78,1.22),aim=rng.uniform(.85,1.2)))
    appearance={}
    if mixed:
        # The same scene/path seed can be crossed with each build and action.
        for i,path in enumerate(sampled_paths):
            path["height"]=float(rng.uniform(*[(.35,.85),(1.65,2.65),(.75,1.65),(1.25,2.2)][i]))
            path["moving"]=i>=2
        palette=[(.13,.21,.34),(.7,.28,.13),(.2,.53,.35),(.48,.14,.32),(.75,.7,.57)]
        for name,colors in (("Dancer",palette),("Floor",[(.18,.12,.08),(.45,.39,.31),(.43,.48,.51)])):
            color=colors[int(rng.integers(len(colors)))]
            bpy.data.materials[name].node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value=(*color,1)
            appearance[name]=color
        for light in bpy.data.lights:
            light.energy*=rng.uniform(.7,1.35)
            appearance[light.name]=dict(energy=light.energy)
    (dst/"camera-paths.json").write_text(json.dumps(dict(seed=seed,room=room,paths=sampled_paths,appearance=appearance),indent=2))
if training_orbits:
    orbit_cameras = [fixed,moving,*extra[:2]]
    for i, cam in enumerate(orbit_cameras):
        cam.name = ("WallLow","WallHigh","MobileA","MobileB")[i] if mixed else f"TrainingOrbit{i+1}"
        cam.data.lens *= sampled_paths[i]["lens"] if sampled_paths else (.94, 1.12, .86, 1.05)[i]
rows = []
for tick, time in enumerate(times):
    frame = tick + 1
    scene.frame_set(frame)
    frac = tick / max(1, len(times)-1)
    angle = math.radians((-65 if rehearsal else -125) + 32 * frac)
    placements = [(fixed, (1.6,-3.8,2.1) if rehearsal else (0,-3.4,1.25)),
                     (moving,(3.5*math.cos(angle),3.5*math.sin(angle),.8 if rehearsal else 1.55)),
                     (extra[0], (3.65,.4,1.3) if rehearsal else (3.45,.15,.78)),
                     (extra[1], (-2.85,2.1,2.0) if rehearsal else (-2.8,2.6,1.7))]
    targets = {}
    if extended:
        phase = 2*math.pi*frac
        orbit = math.radians(25 + 105*frac)
        sign = -1 if rehearsal else 1
        placements.extend([
            (extra[2], (sign*1.45, -4.5+1.4*frac, .48)),
            (extra[3], (-sign*2.7, -3.2, 2.65)),
            (extra[4], (sign*(.6+.65*frac+.05*math.sin(2*phase)), -2.9+.10*math.sin(phase),
                        1.38+.07*math.sin(3*phase))),
            (extra[5], (sign*3.4*math.cos(orbit), 2.65*math.sin(orbit), 1.15+.4*frac)),
        ])
        targets["HighPan"] = (.48*math.sin(phase),0,1.)
        targets["Handheld"] = (.15*math.sin(2*phase),0,1.+.12*math.sin(phase))
    if training_orbits:
        placements = []
        for i, cam in enumerate(orbit_cameras):
            if sampled_paths:
                path=sampled_paths[i]
                theta=math.radians(path["start"]+path["arc"]*(frac if path.get("moving", True) else 0.))
                wave=math.sin(theta+path["phase"])
                radius=path["radius"]+path["drift"]*wave
                placements.append((cam,(radius*math.cos(theta),radius*path["ellipse"]*math.sin(theta),
                                        path["height"]+.18*wave)))
                targets[cam.name]=(.15*wave,0,path["aim"]+.07*math.cos(theta))
                continue
            # Half-turns through distinct azimuths, opposite travel in the second room.
            degrees = 90*i + (27 if rehearsal else -12) + (-1 if rehearsal else 1)*190*frac
            theta = math.radians(degrees)
            radius = 3.75+.55*math.sin(2*theta+.4*i)
            cam_z = (.58, 1.18, 1.74, 2.26)[i] + .20*math.sin(theta)
            placements.append((cam,(radius*math.cos(theta),2.52*math.sin(theta),cam_z)))
            targets[cam.name] = (.12*math.sin(theta),0,1.+.09*math.cos(2*theta))
    for cam, pos in placements:
        target = targets.get(cam.name,(0,0,.98))
        if sample_eight:
            params=camera_offsets[cam.name]
            c,s=math.cos(params["yaw_rad"]),math.sin(params["yaw_rad"])
            x,y,z=pos
            distance=params["distance_ratio"]
            pos=(distance*(c*x-s*y),distance*(s*x+c*y),z+params["height_offset_m"])
            target=(target[0],target[1],target[2]+params["aim_height_offset_m"])
        k, cv, graph = calibrate(scene, cam, pos, target)
        cam.keyframe_insert(data_path="location", frame=frame)
        cam.keyframe_insert(data_path="rotation_euler", frame=frame)
        p = xyz[tick] @ cv[:3,:3].T + cv[:3,3]
        assert p[:,2].min() > 0
        uvw = p @ k.T
        uv = uvw[:,:2] / uvw[:,2:]
        native = np.asarray([list(world_to_camera_view(scene, cam, Vector(j))) for j in xyz[tick]])
        err = float(np.linalg.norm(uv - np.column_stack((width*native[:,0], height*(1-native[:,1]))), axis=1).max())
        assert err < .002
        image = dst / "50hz" / cam.name / f"{tick:04d}.png"
        image.parent.mkdir(exist_ok=True, parents=True)
        scene.camera = cam
        scene.render.filepath = str(image)
        bpy.ops.render.render(write_still=True)
        rows.append(dict(tick=tick,time_s=float(time),camera=cam.name,image=str(image.relative_to(dst)),
                         sha256=sha256(image),K=k.tolist(),world_to_camera_cv=cv.tolist(),
                         joints_px=uv.tolist(),max_residual_px=err))
scene.camera = fixed
scene.frame_set(1)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(dst / (room+".blend")), compress=True)
(dst/"capture-50hz.json").write_text(json.dumps(rows))
