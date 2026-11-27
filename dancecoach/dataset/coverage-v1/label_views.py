"""Recover camera-domain and first-surface labels from verified native Blender scenes."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"DanceMotion-Kimodo-Pilot"))
from render_blender import annotate, CLASS_NAMES

folder=Path(sys.argv[-1])
if (folder/"capture-check.json").is_file():
    checks=json.loads((folder/"capture-check.json").read_text())
else:
    receipt=json.loads((folder/"verified/studio-verification.json").read_text())
    manifest=folder/"studio/capture-50hz.json"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==receipt["manifest_sha256"]
    with np.load(folder/"training.npz") as packed:
        checks={"studio":{"camera_names":packed["cameras"].tolist()}}
with np.load(folder/"geometry.npz") as archive:
    world=archive["xyz"]
    times=archive["time_s"]
summary={}
for room,check in checks.items():
    dst=folder/room
    path=dst/"capture-50hz.json"
    rows=json.loads(path.read_text())
    blend=dst/(room+".blend")
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scene=bpy.context.scene
    cams=check["camera_names"]
    assert len(rows)==len(times)*len(cams)
    by_frame={(r["tick"],r["camera"]):r for r in rows}
    actor=scene.objects["dancer_001"]
    for i,obj in enumerate(sorted((o for o in scene.objects if o.type=="MESH"),key=lambda o:o.name)):
        obj["person_id"]="dancer_001" if obj==actor else "environment"
        obj["annotation_object_index"]=i
    fields={}
    worst=0.
    for ti,t in enumerate(times):
        scene.frame_set(ti+1)
        graph=bpy.context.evaluated_depsgraph_get()
        for ci,cam in enumerate(cams):
            r=by_frame[ti,cam]
            assert r["tick"]==ti and r["camera"]==cam and r["time_s"]==t
            data,err=annotate(scene,scene.objects[cam],world[None,ti],np.asarray(r["K"]),
                              np.asarray(r["world_to_camera_cv"]),graph,["dancer_001"])
            worst=max(worst,err)
            np.testing.assert_allclose(data["uv_px"][0],r["joints_px"],atol=.001,rtol=0)
            for key in ("in_frame","within_clip","first_surface_class","first_hit_object_index","ray_hit_distance_m","depth_m"):
                if key not in fields:
                    fields[key]=np.empty((len(times),len(cams),world.shape[1]),data[key].dtype)
                fields[key][ti,ci]=data[key][0]
    classes=fields["first_surface_class"]
    assert not np.isin(classes,[3,5]).any()
    assert np.array_equal(classes==0,~(fields["in_frame"]&fields["within_clip"]))
    labels=dst/"joint-view-labels.npz"
    np.savez_compressed(labels,**fields,time_s=times,cameras=cams)
    summary[room]=dict(classes={name:int((classes==k).sum()) for k,name in CLASS_NAMES.items()},
        samples=int(classes.size),max_native_projection_px=worst,
        object_indices={int(o["annotation_object_index"]):o.name for o in scene.objects if o.type=="MESH"},
        archive_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),
        camera_manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
(folder/"view-quality.json").write_text(json.dumps(summary,indent=2)+"\n")
