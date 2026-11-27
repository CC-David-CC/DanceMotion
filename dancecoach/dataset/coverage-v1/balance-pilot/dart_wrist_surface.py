"""Run inside Blender. Recover the skinned triangle first seen on each ray to a wrist center."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]/"DanceMotion-Kimodo-Pilot"))
from render_blender import ENDPOINT_EXCLUSION_M


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def label(folder,shoes=False):
    joints=['left_ankle','right_ankle','left_toe','right_toe'] if shoes else ['left_wrist','right_wrist']
    label_name='shoe' if shoes else 'wrist'
    skin=HERE.parents[2]/"fixtures/cesium-man/skin.npz"
    with np.load(skin) as mesh, np.load(folder/"geometry.npz") as geometry, np.load(folder/"training.npz") as pack:
        faces,weights,bones=mesh["faces"],mesh["weights"],mesh["names"].tolist()
        np.testing.assert_array_equal(geometry["faces"],faces)
        vertices=geometry["vertices"]
        joint_ids=[pack["joint_names"].tolist().index(j) for j in joints]
        xyz=pack["xyz"][:,joint_ids]
        times,cameras,cv,rooms=pack["time_s"],pack["cameras"].tolist(),pack["cv"],pack["rooms"].tolist()
    nearby=[["Skeleton_arm_joint_L__3_","Skeleton_arm_joint_L__2_"],["Skeleton_arm_joint_R__2_","Skeleton_arm_joint_R__3_"]]
    description="Barycentric interpolation of skinning weights at the first surface on the ray to each internal wrist. Local weight sums same-side forearm and hand influences."
    if shoes:
        nearby=[[f"leg_joint_{side}_3",f"leg_joint_{side}_5"] for side in ("L","R","L","R")]
        description="First-hit triangle weights on rays to ankle and toe centers. Local weight sums the same-side foot and toe bones."
    result=dict(skin_sha256=digest(skin),geometry_sha256=digest(folder/"geometry.npz"),local_weight_bones=nearby,
                method=description,
                rooms={})
    for r,room in enumerate(rooms):
        path=folder/room
        with np.load(path/"joint-view-labels.npz") as native:
            classes=native["first_surface_class"][:,:,joint_ids]
            distances=native["ray_hit_distance_m"][:,:,joint_ids]
            np.testing.assert_array_equal(native["time_s"],times)
            assert native["cameras"].tolist()==cameras
        bpy.ops.wm.open_mainfile(filepath=str(path/(room+".blend")))
        scene=bpy.context.scene
        actor=scene.objects["dancer_001"]
        np.testing.assert_array_equal(np.array([tuple(p.vertices) for p in actor.data.polygons]),faces)
        np.testing.assert_allclose(np.asarray(actor.matrix_world),np.eye(4),atol=1e-9,rtol=0)
        indices=np.full(classes.shape,-1,np.int32)
        points=np.full((*classes.shape,3),np.nan)
        max_distance_error=0.
        for tick in range(len(times)):
            scene.frame_set(tick+1)
            graph=bpy.context.evaluated_depsgraph_get()
            for c,name in enumerate(cameras):
                camera=scene.objects[name]
                center=np.asarray(camera.matrix_world.translation)
                for side in np.flatnonzero(classes[tick,c]==2):
                    ray=xyz[tick,side]-center
                    length=np.linalg.norm(ray)
                    direction=ray/length
                    near=camera.data.clip_start/(cv[r,tick,c,2,:3]@direction)
                    start=center+direction*near
                    hit,point,_,index,obj,_=scene.ray_cast(graph,Vector(start),Vector(direction),
                                                           distance=length-near-ENDPOINT_EXCLUSION_M)
                    assert hit and obj.name==actor.name and index>=0
                    indices[tick,c,side]=index
                    points[tick,c,side]=point
                    discrepancy=abs(np.linalg.norm(np.asarray(point)-start)-distances[tick,c,side])
                    max_distance_error=max(discrepancy,max_distance_error)
        assert max_distance_error < 2e-5, max_distance_error
        mask=indices>=0
        ti,ci,si=np.where(mask)
        face=faces[indices[mask]]
        tri=vertices[ti[:,None],face].astype(float)
        ab,ac=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
        relative=points[mask]-tri[:,0]
        normal=np.cross(ab,ac)
        area2=np.sum(normal**2,axis=1)
        assert (area2>0).all()
        b=np.sum(np.cross(relative,ac)*normal,axis=1)/area2
        c=np.sum(np.cross(ab,relative)*normal,axis=1)/area2
        bary=np.column_stack([1-b-c,b,c])
        reconstructed=np.einsum("ni,nik->nk",bary,tri)
        error=np.linalg.norm(reconstructed-points[mask],axis=-1)
        assert error.max()<2e-5 and bary.min()>-.005 and bary.max()<1.005, (error.max(),bary.min(),bary.max())
        bary=np.clip(bary,0,1)
        bary/=bary.sum(axis=1,keepdims=True)
        mixed=np.einsum("ni,nik->nk",bary,weights[face])
        np.testing.assert_allclose(mixed.sum(axis=1),1.,atol=1e-6,rtol=0)
        barycentric=np.full((*classes.shape,3),np.nan,np.float32)
        influences=np.full((*classes.shape,len(bones)),np.nan,np.float32)
        local=np.full(classes.shape,np.nan,np.float32)
        barycentric[mask]=bary
        influences[mask]=mixed
        for side,names in enumerate(nearby):
            same=si==side
            local[ti[same],ci[same],side]=mixed[same][:,[bones.index(n) for n in names]].sum(axis=1)
        archive=path/(label_name+"-surfaces.npz")
        np.savez_compressed(archive,cameras=cameras,time_s=times,joints=joints,bones=bones,
                            first_surface_class=classes,face_index=indices,barycentric=barycentric,
                            hit_world_m=points.astype(np.float32),skin_weights=influences,local_weight=local)
        dominant=local>=.5
        counts={"shoe_rays" if shoes else "wrist_rays":int(classes.size),
                "same_side_foot_toe_majority" if shoes else "same_side_forearm_hand_majority":int(dominant.sum())}
        result["rooms"][room]=dict(**counts,first_hit_dancer=int(mask.sum()),
            other_weights_majority=int((mask&~dominant).sum()),
            no_skin_weights=int((~mask).sum()),max_native_hit_distance_error_m=float(max_distance_error),
            max_triangle_plane_error_m=float(error.max()),native_labels_sha256=digest(path/"joint-view-labels.npz"),
            blend_sha256=digest(path/(room+".blend")),archive_sha256=digest(archive))
    (folder/(label_name+"-surfaces.json")).write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    label(Path(sys.argv[-1]).resolve(),shoes="--shoes" in sys.argv)
