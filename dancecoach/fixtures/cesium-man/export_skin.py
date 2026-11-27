"""Extract rest geometry and skin weights from the attributed glTF using Blender."""
from pathlib import Path
import bpy
import numpy as np

folder = Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(folder/'CesiumMan.glb'))
mesh = next(o for o in bpy.context.scene.objects if o.type=='MESH')
arm = next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
names = [b.name for b in arm.data.bones]
# Model faces -Y. Turn to face the studio camera at +Y.
flip = np.array([-1,-1,1])
heads = np.array([arm.matrix_world@b.head_local for b in arm.data.bones])*flip
vertices = np.array([mesh.matrix_world@v.co for v in mesh.data.vertices])*flip
weights = np.zeros((len(vertices),len(names)))
for v in mesh.data.vertices:
    for g in v.groups:
        weights[v.index,names.index(mesh.vertex_groups[g.group].name)] = g.weight
weights /= weights.sum(1,keepdims=True)
mesh.data.calc_loop_triangles()
faces = np.array([tri.vertices[:] for tri in mesh.data.loop_triangles])
img = next(i for i in bpy.data.images if i.packed_file)
pixels = np.array(img.pixels[:]).reshape(img.size[1],img.size[0],4)
uv = mesh.data.uv_layers.active.data
centers = np.array([np.mean([uv[i].uv[:] for i in tri.loops],axis=0) for tri in mesh.data.loop_triangles])
xy = (centers*np.array(img.size)).astype(int)%np.array(img.size)
colors = pixels[xy[:,1],xy[:,0],:3]**(1/2.2)
np.savez_compressed(folder/'skin.npz',vertices=vertices,heads=heads,weights=weights,names=names,faces=faces,colors=colors)
