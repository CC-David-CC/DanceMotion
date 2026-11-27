"""Capture native MotionGPT joint proxies with the pilot's calibrated Blender ray annotator."""
import colorsys
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[2]/'DanceMotion-Kimodo-Pilot'))
from render_blender import setup_world, make_geometry, calibrate, annotate, camera_poses, sha256, write_json, CLASS_NAMES

names='pelvis left_hip right_hip spine1 left_knee right_knee spine2 left_ankle right_ankle spine3 left_foot right_foot neck left_collar right_collar head left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist'.split()
parents=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
skeleton=dict(names=names,geometry=[dict(type='sphere',size=[.095 if j==15 else .045],name=name,body_index=j) for j,name in enumerate(names)])
physical_training='--physical-training' in sys.argv
travel='--travel' in sys.argv
crossing=travel or '--crossing' in sys.argv
original_rig='--original-rig' in sys.argv
transfer=original_rig or '--transfer' in sys.argv
scene_root=root/('travel-scenes' if travel else 'crossing-scenes' if crossing else 'physical-training-scenes' if physical_training else 'transfer-scenes' if transfer else 'scenes')
isolated='--isolated' in sys.argv
shared=crossing or physical_training or transfer or isolated or '--shared-color' in sys.argv
double=shared or '--double' in sys.argv
width,height=(640,480) if double else (320,240)
for source in sorted(scene_root.iterdir()):
    if double and not (crossing or transfer or physical_training) and not source.name.endswith('-10'):continue
    out=source/('blender-isolated' if isolated else 'blender-original' if original_rig else 'blender-shared' if shared else 'blender-640' if double else 'blender')
    if (out/'report.json').exists():continue
    out.mkdir(exist_ok=True)
    manifest=json.loads((source/'scene.json').read_text())
    assert sha256(source/'world-motion.npz')==manifest['world_sha256']
    with np.load(source/'world-motion.npz') as m:
        xyz=m['positions_y_up'][...,[0,2,1]]*[1,-1,1]
        times=m['time_s']
    tracks=manifest['tracks']
    ids=[t['id'] for t in tracks]
    # Sphere enclosing the entire motion, with margin at the narrowest field of view.
    lo=xyz.min(axis=(0,1,2));hi=xyz.max(axis=(0,1,2))
    target=(lo+hi)/2
    radius=np.linalg.norm(xyz-target,axis=-1).max()/math.sin(math.radians(25))*1.12
    fixed=[]
    for name,angle,h in [('front',90,.14),('side',180,.14),('diagonal',50,.35),('low',120,-.04)]:
        if physical_training:
            angle+=19
            h+=.09
        if transfer and not original_rig:
            angle+=38
            h+=.19
        a=math.radians(angle)
        pos=target+radius*np.array([math.cos(a),math.sin(a),h])
        pos[2]=max(.18,pos[2])
        fixed.append(dict(id=name,position=pos.tolist()))
    cameras=dict(fixed=fixed,moving=dict(id='orbit',start_angle_rad=.65 if physical_training else .95 if transfer and not original_rig else .35,end_angle_rad=2.9 if physical_training else 3.2 if transfer and not original_rig else 2.6,center=target.tolist(),
                                        radius=radius,z=float(target[2]+.25*radius)),fov_y_degrees=54 if physical_training else 58 if transfer and not original_rig else 50)
    if crossing:
        cameras['fixed']=fixed[:1]
        cameras['moving'].update(start_angle_rad=-.55,end_angle_rad=.55,z=float(target[2]+.09*radius))
    if travel:
        cameras['moving'].update(start_angle_rad=.12,end_angle_rad=.42)
    if isolated:
        tracks=tracks[:1]
        ids=ids[:1]
        xyz=xyz[:,:1]
    actors=[dict(person_id=pid,color=[*colorsys.hsv_to_rgb((0 if shared else i*.618%1),.65,.8),1]) for i,pid in enumerate(ids)]
    scene,cam,joints,objects=setup_world(dict(instances=actors,width=width,height=height,cameras=cameras,fps=manifest.get("fps",20),render_samples=3),skeleton)
    bones=[]
    for actor,pid in enumerate(ids):
        mat=bpy.data.materials[pid]
        for j,parent in enumerate(parents):
            if parent<0:continue
            obj=make_geometry(dict(name='link_'+names[j],type='capsule',fromto=[0,0,0,0,0,1],size=[.032]),None,mat,pid,len(objects))
            objects.append(obj.name)
            bones.append((actor,j,parent,obj))
    indices=np.linspace(0,len(times)-1,54 if physical_training else 8).round().astype(int)
    if crossing:indices=np.arange(len(times))
    observations={}
    shots=[]
    peak_error=0.
    for idx in indices:
        pos=xyz[idx]
        for actor,js in enumerate(joints):
            for j,obj in enumerate(js):obj.location=pos[actor,j]
        for actor,j,parent,obj in bones:
            start=Vector(pos[actor,parent]);delta=Vector(pos[actor,j])-start
            obj.location=start+delta/2
            obj.rotation_mode='QUATERNION'
            obj.rotation_quaternion=Vector((0,0,1)).rotation_difference(delta) if delta.length>1e-7 else (1,0,0,0)
            obj.scale.z=delta.length
        bpy.context.view_layer.update()
        actual=np.array([[list(j.matrix_world.translation) for j in js] for js in joints])
        np.testing.assert_allclose(actual,pos,atol=1e-5)
        for view,location in camera_poses(cameras,times[idx],0,times[-1]):
            k,m,graph=calibrate(scene,cam,location,target)
            labels,error=annotate(scene,cam,actual,k,m,graph,ids)
            peak_error=max(peak_error,error)
            observations.setdefault(view,[]).append(labels)
            image=out/view/f'{idx:04d}.png'
            image.parent.mkdir(exist_ok=True)
            scene.render.filepath=str(image)
            bpy.ops.render.render(write_still=True)
            shots.append(dict(view=view,tick=int(idx),time_s=float(times[idx]),K=k.tolist(),world_to_camera_cv=m.tolist(),
                              path=str(image.relative_to(out)),sha256=sha256(image)))
    for view,rows in observations.items():
        np.savez_compressed(out/f'{view}.npz',ticks=indices,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    write_json(out/'report.json',dict(scene=source.name,source_sha256=manifest['world_sha256'],tracks=tracks,joints=names,
               objects=objects,classes=CLASS_NAMES,world='Blender Z-up; MotionGPT x,-z,y',width=width,height=height,
               materials=actors,owner_ids=dict(enumerate(ids,1)),max_error_px=peak_error,shots=shots))
