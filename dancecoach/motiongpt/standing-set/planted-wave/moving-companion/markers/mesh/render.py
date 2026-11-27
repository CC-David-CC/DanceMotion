"""Replace stick geometry by the skinned body while replaying the archived camera transforms."""
from pathlib import Path
import json
import sys
import numpy as np

out=Path(__file__).resolve().parent
wave=out.parents[2]
trial,=(wave/'composed-half-speed').glob('*torso1.1*/motion.npz')
try:
    import bpy
except ImportError:
    sys.path.insert(0,str(wave.parents[1]))
    from cesium_skin import skin,faces
    with np.load(trial) as z:
        poses=z['positions_y_up'][:,:,[0,2,1]]*[1,-1,1]
    np.savez_compressed(out/'surface.npz',vertices=np.asarray([skin(p,1.1) for p in poses],np.float32),faces=faces)
else:
    from mathutils import Matrix
    sys.path.insert(0,str(out.parent))
    from add_boards import add_boards
    view=sys.argv[-1]
    assert view in ('front','moving')
    scene=bpy.context.scene
    for obj in scene.objects:
        if obj.type=='MESH':
            obj.hide_render=True
    archive=np.load(out/'surface.npz')
    vertices=archive['vertices']
    mesh=bpy.data.meshes.new('realized dancer')
    mesh.from_pydata(vertices[0].tolist(),[],archive['faces'].tolist())
    actor=bpy.data.objects.new('realized dancer',mesh)
    scene.collection.objects.link(actor)
    actor.color=(.44,.57,.72,1)
    if view=='moving':
        add_boards(out.parent)
        matrices=[r['world_to_camera'] for r in json.loads((out.parent/'camera.json').read_text())['shots']]
    else:
        matrices=[json.loads((wave/'composed-half-speed/camera-matrices.json').read_text())['front']['world_to_camera']]*len(vertices)
    for t,m in enumerate(matrices):
        scene.frame_set(t+1)
        scene.camera.matrix_world=Matrix(m).inverted()
        mesh.vertices.foreach_set('co',vertices[t].ravel())
        mesh.update()
        scene.render.filepath=str(out/'rgb/wave'/view/f'{t:04}.png')
        bpy.ops.render.render(write_still=True)
