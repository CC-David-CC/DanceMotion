"""Compose two full-rate simulated phrase replays for shared-room capture."""
import hashlib
import json
from pathlib import Path
import sys
import bpy

second,output = map(Path, sys.argv[sys.argv.index("--")+1:])
output.mkdir(parents=True,exist_ok=True)
first = Path(bpy.data.filepath)
scene = bpy.context.scene
for obj in scene.objects:
    if obj.type == "MESH":
        obj["subject"] = "simulated-dancer-001"
with bpy.data.libraries.load(str(second.resolve())) as (available,selected):
    names = [n for n in available.objects if n.startswith(("joint_","segment_","sole_"))]
    selected.objects = names.copy()
anchor = bpy.data.objects.new("second_dancer_origin",None)
scene.collection.objects.link(anchor)
anchor.location = (0,-1.1,0)
for name,obj in zip(names,selected.objects,strict=True):
    scene.collection.objects.link(obj)
    obj.name = "second_" + name
    obj["subject"] = "simulated-dancer-002"
    obj.parent = anchor
assert sum(obj.name.startswith("second_joint_") for obj in scene.objects)==22
metadata = [dict(subject=f"simulated-dancer-00{i}",source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),translation_m=xyz)
            for i,path,xyz in [(1,first,[0,0,0]),(2,second,list(anchor.location))]]
(output/"composition.json").write_text(json.dumps(metadata,indent=2)+"\n")
bpy.ops.wm.save_as_mainfile(filepath=str((output/"pair.blend").resolve()))
