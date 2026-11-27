"""Render deforming meshes with the archived Blender cameras and original shared studio."""
import json,sys
from pathlib import Path
import bpy,numpy as np
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view
folder=Path(sys.argv[-1]).resolve()
sys.path.insert(0,str(folder.parent))
from render_blender import setup_world,material,sha256
cfg=json.loads((folder/'scene.json').read_text())
scene,cam,_,_=setup_world(dict(instances=[],width=640,height=480,cameras=dict(fov_y_degrees=50),fps=50,render_samples=3),dict(names=[],geometry=[]))
with np.load(folder/'mesh.npz') as f:
    verts,faces,xyz=f['vertices'],f['faces'],f['xyz']
meshes=[]
for i,track in enumerate(cfg['tracks']):
    mesh=bpy.data.meshes.new(track['id'])
    mesh.from_pydata(verts[0,i].tolist(),[],faces.tolist())
    obj=bpy.data.objects.new(track['id'],mesh);scene.collection.objects.link(obj)
    mesh.materials.append(material(track['id'],cfg['materials'][i]['color']))
    meshes.append(mesh)
refs={v:np.load(folder/(v+'-targets.npy')) for v in ('front','orbit')}
rows=[]
for shot in cfg['shots']:
    t,v=shot['tick'],shot['view']
    for i,mesh in enumerate(meshes):
        mesh.vertices.foreach_set('co',verts[t,i].ravel());mesh.update()
    if 'K' in shot:
        # The studio camera uses a vertical sensor and square render pixels.
        cam.data.lens=cam.data.sensor_height*shot['K'][1][1]/scene.render.resolution_y
    cam.matrix_world=Matrix(np.linalg.inv(shot['world_to_camera_cv'])@np.diag([1,-1,-1,1]))
    bpy.context.view_layer.update()
    ndc=np.array([list(world_to_camera_view(scene,cam,Vector(p))) for p in xyz[t].reshape(-1,3)])
    pixels=np.stack([640*ndc[:,0],480*(1-ndc[:,1])],axis=-1)
    err=float(np.linalg.norm(pixels-refs[v][t].reshape(-1,2),axis=1).max())
    assert err<.002,(v,t,err)
    image=folder/v/f'{t:04d}.png'
    image.parent.mkdir(exist_ok=True)
    scene.render.filepath=str(image)
    bpy.ops.render.render(write_still=True)
    rows.append(dict(tick=t,view=v,time_s=shot['time_s'],max_joint_residual_px=err,sha256=sha256(image)))
(folder/'capture.json').write_text(json.dumps(rows))
