"""Capture two admitted independent replays together on a verified camera timeline."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"DanceMotion-Kimodo-Pilot"))
from render_blender import annotate, material, sha256

first,second,out=map(Path,sys.argv[-4:-1])
room=sys.argv[-1]
dst=out/room
dst.mkdir(parents=True,exist_ok=True)
first_start = int(sys.argv[sys.argv.index("--first-start-tick") + 1]) if "--first-start-tick" in sys.argv else 0
second_start = int(sys.argv[sys.argv.index("--second-start-tick") + 1]) if "--second-start-tick" in sys.argv else 0
with np.load(first/"geometry.npz") as f,np.load(second/"geometry.npz") as g:
    if not 0 <= second_start < len(g["time_s"]) - 1:
        raise ValueError("Second source offset must leave at least two ticks")
    if not 0 <= first_start < len(f["time_s"]) - 1:
        raise ValueError("First source offset must leave at least two ticks")
    available=min(len(f["time_s"])-first_start,len(g["time_s"])-second_start)
    ticks=int(sys.argv[sys.argv.index("--ticks")+1]) if "--ticks" in sys.argv else available
    if not 2 <= ticks <= available:
        raise ValueError("Scene length exceeds the shared source interval")
    first_slice=slice(first_start,first_start+ticks)
    second_slice=slice(second_start,second_start+ticks)
    time=f["time_s"][:ticks]
    np.testing.assert_allclose(time,g["time_s"][second_slice]-g["time_s"][second_start],rtol=0,atol=1e-10)
    np.testing.assert_allclose(time,f["time_s"][first_slice]-f["time_s"][first_start],rtol=0,atol=1e-10)
    first_verts=f["vertices"][first_slice]
    verts=g["vertices"][second_slice]
    faces=g["faces"]
    offsets=np.array([[-.54,-.16,0],[.54,.16,0]])
    # Physically isolated replays may only be composed when their entire
    # skin envelopes are disjoint along at least one horizontal axis.
    layout=int(sys.argv[sys.argv.index("--layout-seed")+1]) if "--layout-seed" in sys.argv else None
    direction=np.array([1.,0.,0.])
    if layout is not None:
        rng=np.random.default_rng(layout)
        theta=rng.uniform(-np.pi,np.pi)
        direction=np.array([np.cos(theta),np.sin(theta),0.])
        offsets=np.array([-.5*direction,.5*direction])*rng.uniform(.9,1.4)
    left_bound=(first_verts@direction).max()+np.dot(offsets[0],direction)
    right_bound=(verts@direction).min()+np.dot(offsets[1],direction)
    separation=max(0.,.05-(right_bound-left_bound))
    offsets[0]-=.5*separation*direction
    offsets[1]+=.5*separation*direction
    gap=float(right_bound-left_bound+separation)
    world=np.stack((f["xyz"][first_slice]+offsets[0],g["xyz"][second_slice]+offsets[1]),axis=1)
    assert gap>=.049999 and np.allclose(np.diff(time),.02)
    lengths=[len(f["time_s"]),len(g["time_s"])]
srcs=[]
for i,folder in enumerate((first,second)):
    record=json.loads((folder/"motion-check.json").read_text())
    assert record["admission"]["accepted"] and sha256(folder/"geometry.npz")==record["admission"]["geometry_sha256"]
    with np.load(folder/"motion.npz") as f:
        group=hashlib.sha256(f["positions_y_up"].tobytes()).hexdigest()
    srcs.append(dict(id=f"dancer_{i+1:03}",shard=folder.name,group=group,translation_m=offsets[i].tolist(),
                     source_start_tick=(first_start,second_start)[i],source_end_tick=(first_start,second_start)[i]+ticks-1,complete_source_interval=ticks==lengths[i]))
    if "split_group" in record:
        srcs[-1].update(split_group=record["split_group"],controller_trial=record["controller_trial"])
assert srcs[0]["group"]!=srcs[1]["group"]
ids=[s["id"] for s in srcs]
bpy.ops.wm.open_mainfile(filepath=str((first/room/(room+".blend")).resolve()))
scene=bpy.context.scene
scene.frame_end=ticks
if "--cuda" in sys.argv:
    prefs=bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type="CUDA"
    prefs.refresh_devices()
    assert any(d.type=="CUDA" for d in prefs.devices)
    for device in prefs.devices: device.use=device.type=="CUDA"
    scene.cycles.device="GPU"
actor=scene.objects[ids[0]]
actor.location+=Vector(offsets[0])
if first_start:
    keys=actor.data.shape_keys
    keys.animation_data_clear()
    for t in range(ticks):
        keys.eval_time=keys.key_blocks[f"tick_{first_start+t}"].frame
        keys.keyframe_insert(data_path="eval_time",frame=t+1)
mesh=bpy.data.meshes.new("second dancer skin")
mesh.from_pydata(verts[0].tolist(),[],faces.tolist())
other=bpy.data.objects.new(ids[1],mesh)
scene.collection.objects.link(other)
other.location=Vector(offsets[1])
if layout is not None and layout%2==0:
    mesh.materials.append(actor.data.materials[0])
else:
    mesh.materials.append(material("Second dancer",(.58,.29,.16,1)))
other.shape_key_add(name="Basis")
keys=mesh.shape_keys
keys.use_relative=False
for i,v in enumerate(verts):
    key=other.shape_key_add(name=f"tick_{i}")
    key.data.foreach_set("co",v.ravel())
    key.interpolation="KEY_LINEAR"
    keys.eval_time=key.frame
    keys.keyframe_insert(data_path="eval_time",frame=i+1)
for j,obj in enumerate(sorted((o for o in scene.objects if o.type=="MESH"),key=lambda o:o.name)):
    obj["annotation_object_index"]=j
    obj["person_id"]=obj.name if obj.name in ids else "environment"
cams=json.loads((first/"capture-check.json").read_text())[room]["camera_names"]
records=json.loads((first/room/"capture-50hz.json").read_text())
k_all=np.empty((ticks,len(cams),3,3))
cv_all=np.empty((ticks,len(cams),4,4))
fields={}
images=[]
worst=0.
mesh_error=0.
for t in range(ticks):
    scene.frame_set(t+1)
    graph=bpy.context.evaluated_depsgraph_get()
    for obj,expected,offset in ((actor,first_verts[t],offsets[0]),(other,verts[t],offsets[1])):
        animated=obj.evaluated_get(graph)
        coordinates=np.empty_like(expected)
        animated.data.vertices.foreach_get("co",coordinates.ravel())
        matrix=np.asarray(animated.matrix_world)
        actual=coordinates@matrix[:3,:3].T+matrix[:3,3]
        error=float(np.abs(actual-(expected+offset)).max())
        if error>2e-5:
            raise ValueError(f"{obj.name} mesh disagrees with source at tick {t} by {error} m")
        mesh_error=max(mesh_error,error)
    for c,name in enumerate(cams):
        record=records[t*len(cams)+c]
        assert record["tick"]==t and record["camera"]==name
        cam=scene.objects[name]
        k=k_all[t,c]=np.array(record["K"])
        cv=cv_all[t,c]=np.diag([1,-1,-1,1])@np.array(cam.matrix_world.inverted())
        np.testing.assert_allclose(cv,record["world_to_camera_cv"],atol=2e-5)
        labels,error=annotate(scene,cam,world[t],k,cv,graph,ids)
        worst=max(worst,error)
        for key in ("uv_px","depth_m","in_frame","within_clip","first_surface_owner","first_surface_class","ray_hit_distance_m"):
            if key not in fields:
                fields[key]=np.empty((ticks,len(cams),*labels[key].shape),labels[key].dtype)
            fields[key][t,c]=labels[key]
        file=Path("rgb")/name/f"{t:04d}.png"
        (dst/file).parent.mkdir(exist_ok=True,parents=True)
        scene.camera=cam
        scene.render.filepath=str((dst/file).resolve())
        bpy.ops.render.render(write_still=True)
        images.append(dict(tick=t,camera=name,file=str(file),sha256=sha256(dst/file)))
scene.camera=scene.objects[cams[0]]
scene.frame_set(1)
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str((dst/(room+".blend")).resolve()),compress=True)
np.savez_compressed(dst/"observations.npz",**fields,xyz=world,time_s=time,K=k_all,cv=cv_all,cameras=cams,subjects=ids)
(dst/"images.json").write_text(json.dumps(images)+"\n")
(dst/"scene.json").write_text(json.dumps(dict(subjects=srcs,frames=ticks,images=len(images),
    layout_seed=layout,separating_axis=direction.tolist(),min_horizontal_skin_gap_m=gap,max_projection_error_px=worst,max_mesh_coordinate_error_m=mesh_error,
    cross_person_hits=int((fields["first_surface_class"]==3).sum())),indent=2)+"\n")
