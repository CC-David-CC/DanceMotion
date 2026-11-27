"""Run in Blender on the opposite-balances scene to verify complementary ankle rays."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector, geometry

folder, skin_file = map(Path, sys.argv[-2:])
pack=np.load(folder/'training.npz')
support=np.load(folder/'support-window-labels.npz')
skin=np.load(skin_file)
faces,weights,bones=skin['faces'],skin['weights'],skin['names'].tolist()
v=support['sustained_load_above_10N']
ticks=support['frame_end'][~v[:,0,0]&v[:,0,1]&v[:,1,0]&~v[:,1,1]]
classes,world=pack['first_surface_class'],pack['world_m']
summary=[]
for ri,room in enumerate(pack['rooms'].tolist()):
    bpy.ops.wm.open_mainfile(filepath=str(folder/room/(room+'.blend')))
    scene=bpy.context.scene
    for si,(side,bone_side) in enumerate([('left','L'),('right','R')]):
        subject=pack['subjects'][si]
        actor=scene.objects[str(subject)]
        np.testing.assert_array_equal([tuple(f.vertices) for f in actor.data.polygons],faces)
        ji=pack['joint_names'].tolist().index(side+'_ankle')
        foot=[bones.index(f'leg_joint_{bone_side}_{i}') for i in (3,5)]
        selected=ticks[world[ri,ticks,si,ji,2]-world[ri,0,si,ji,2]>=.035]
        results=[]
        for t in selected:
            cls=classes[ri,t,:,si,ji]
            if 3 not in cls:continue
            scene.frame_set(int(t)+1)
            graph=bpy.context.evaluated_depsgraph_get()
            evaluated=actor.evaluated_get(graph)
            clear=[]
            for ci in np.flatnonzero(cls==2):
                cam=scene.objects[str(pack['cameras'][ci])]
                center=cam.matrix_world.translation
                ray=Vector(world[ri,t,si,ji])-center
                direction=ray.normalized()
                depth=(cam.matrix_world.to_quaternion().inverted()@direction).z
                near=-cam.data.clip_start/depth
                hit,point,_,index,obj,_=scene.ray_cast(graph,center+near*direction,direction,distance=ray.length-near-1e-6)
                assert hit and obj.name==subject
                ids=faces[index]
                triangle=[evaluated.matrix_world@evaluated.data.vertices[int(i)].co for i in ids]
                bary=geometry.barycentric_transform(point,*triangle,Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
                assert min(bary)>-.005 and max(bary)<1.005
                if np.asarray(bary)@weights[ids][:,foot].sum(axis=1)>=.5:
                    clear.append(str(pack['cameras'][ci]))
            results.append(dict(tick=int(t),same_side_views=clear))
        summary.append(dict(room=room,subject=str(subject),crossed=len(results),with_same_side=sum(bool(r['same_side_views']) for r in results),samples=results))
(folder/'group-ankle-surface-check.json').write_text(json.dumps(summary,indent=2)+'\n')
