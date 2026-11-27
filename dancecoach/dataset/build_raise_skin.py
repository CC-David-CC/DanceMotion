"""Run with ordinary Python to prepare vertices, then Blender -b front.blend -P this_file to bind them."""
import json
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
folder=here/'raise-471-projections'
capture=json.loads((folder/'rgb-samples/cam-0488/capture.json').read_text())
frames=[row['frame'] for row in capture['samples']]
try:
    import bpy
except ImportError:
    sys.path.insert(0,str(here.parent/'motiongpt'))
    from cesium_skin import faces, skin
    motion=here.parent/json.loads((folder/'report.json').read_text())['source']
    with np.load(motion) as data:
        poses=data['positions_y_up'][np.asarray(frames)-1][:,:,[0,2,1]]*[1,-1,1]
    np.savez_compressed(folder/'skin-geometry.npz',poses=poses,faces=faces,
                        vertices=np.array([skin(p,1.) for p in poses],dtype=np.float32))
else:
    with np.load(folder/'skin-geometry.npz') as data:
        poses,vertices,faces=data['poses'],data['vertices'],data['faces']
    scene=bpy.context.scene
    for obj in scene.objects:
        if obj.type=='MESH':obj.hide_render=True
    mesh=bpy.data.meshes.new('Cesium Man deformed surface')
    mesh.from_pydata(vertices[0].tolist(),[],faces.tolist())
    dancer=bpy.data.objects.new('Dancer',mesh)
    scene.collection.objects.link(dancer)
    dancer.color=(.44,.57,.72,1.)
    dancer.shape_key_add(name='Basis')
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        joints=np.array([list(scene.objects[f'joint_{j:02}'].matrix_world.translation) for j in range(22)])
        assert np.max(np.abs(poses[i]-joints))<1e-5
        key=dancer.shape_key_add(name=f'Sample {frame}')
        key.data.foreach_set('co',vertices[i].ravel())
        for f,value in [(frame-1,0.),(frame,1.),(frame+1,0.)]:
            key.value=value
            key.keyframe_insert('value',frame=f)
    for i,frame in enumerate(frames):
        scene.frame_set(frame)
        evaluated=dancer.evaluated_get(bpy.context.evaluated_depsgraph_get())
        coords=np.empty(vertices[i].size,dtype=np.float32)
        evaluated.data.vertices.foreach_get('co',coords)
        assert np.max(np.abs(coords-vertices[i].ravel()))<1e-5
    scene.frame_set(frames[0])
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/'raise-471-skin-samples.blend'))
