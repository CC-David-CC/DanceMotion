"""Verify the time, forces, skinned-hit positions and projections in the released capture packs."""
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def check(folder, mesh):
    with np.load(folder/"geometry.npz") as geometry, np.load(folder/"training.npz") as pack, np.load(folder/"trajectory.npz") as trajectory:
        times=pack["time_s"]
        cameras=pack["cameras"]
        wrists=[pack["joint_names"].tolist().index(n) for n in ("left_wrist","right_wrist")]
        vertices=geometry["vertices"]
        faces=geometry["faces"]
        np.testing.assert_array_equal(faces,mesh["faces"])
        with np.load(folder/"camera-intervals.npz") as loads:
            np.testing.assert_array_equal(loads["time_start_s"],times[:-1])
            np.testing.assert_array_equal(loads["time_end_s"],times[1:])
            assert len(trajectory["load_N"])==loads["native_step_stop"][-1]
            means=trajectory["load_N"][:,:2].reshape(-1,40,2).mean(axis=1)
            np.testing.assert_allclose(loads["shoe_mean_normal_force_N"],means,atol=1e-8,rtol=0)
        cv,K,uv=pack["cv"],pack["K"],pack["joints_rgb_px"][:,:,:,wrists]*6
        rooms=pack["rooms"].tolist()
    results={}
    for r,room in enumerate(rooms):
        with np.load(folder/room/"wrist-surfaces.npz") as skin, np.load(folder/room/"joint-view-labels.npz") as labels:
            np.testing.assert_array_equal(skin["first_surface_class"],labels["first_surface_class"][:,:,wrists])
            np.testing.assert_array_equal(skin["bones"],mesh["names"])
            np.testing.assert_array_equal(skin["time_s"],times)
            np.testing.assert_array_equal(skin["cameras"],cameras)
            indices=skin["face_index"]
            mask=indices>=0
            np.testing.assert_array_equal(mask,skin["first_surface_class"]==2)
            assert np.isnan(skin["local_weight"][~mask]).all()
            ticks,cams,side=np.where(mask)
            triangles=faces[indices[mask]]
            bary=skin["barycentric"][mask]
            weights=np.einsum("ni,nik->nk",bary,mesh["weights"][triangles])
            np.testing.assert_allclose(weights,skin["skin_weights"][mask],atol=2e-7,rtol=0)
            expected=np.empty(len(ticks))
            for j,bones in enumerate((("Skeleton_arm_joint_L__3_","Skeleton_arm_joint_L__2_"),
                                      ("Skeleton_arm_joint_R__2_","Skeleton_arm_joint_R__3_"))):
                expected[side==j]=weights[side==j][:,[mesh["names"].tolist().index(n) for n in bones]].sum(axis=1)
            np.testing.assert_allclose(skin["local_weight"][mask],expected,atol=2e-7,rtol=0)
            # Reconstruct the surface point solely from simulation mesh vertices and the saved triangle coordinates.
            point=np.einsum("ni,nik->nk",bary,vertices[ticks[:,None],triangles])
            error=np.linalg.norm(point-skin["hit_world_m"][mask],axis=1)
            camera=cv[r,ticks,cams]
            camera_point=np.einsum("nij,nj->ni",camera[:,:,:3],point)+camera[:,:,3]
            pixels=np.einsum("nij,nj->ni",K[r,ticks,cams],camera_point)
            reproj=np.linalg.norm(pixels[:,:2]/pixels[:,2:]-uv[r,ticks,cams,side],axis=1)
            assert error.max()<2e-5 and reproj.max()<.01, (error.max(),reproj.max())
            results[room]=dict(wrist_rays=int(mask.size),skin_intersections=int(mask.sum()),
                peak_reconstructed_hit_error_m=float(error.max()),peak_wrist_projection_error_px=float(reproj.max()))
            previous=folder.parent.parent/"refined-captures"/folder.name
            earlier_label=previous/room/"wrist-surfaces.npz"
            if earlier_label.exists():
                with np.load(previous/"training.npz") as old_pack:
                    np.testing.assert_array_equal(old_pack["cv"][r],cv[r])
                    np.testing.assert_array_equal(old_pack["K"][r],K[r])
                    np.testing.assert_array_equal(old_pack["joints_rgb_px"][r][:,:,wrists,:]*6,uv[r])
                with np.load(earlier_label) as old:
                    np.testing.assert_array_equal(old["time_s"],times)
                    np.testing.assert_array_equal(old["cameras"],cameras)
                    before=old["local_weight"]>=.5
                    after=skin["local_weight"]>=.5
                    results[room]["matched_earlier_skin"]=dict(local_gained=int((after&~before).sum()),
                        local_lost=int((before&~after).sum()),
                        changed_coarse_first_surface=int((old["first_surface_class"]!=skin["first_surface_class"]).sum()))
    return results


def main():
    matrix=json.loads((HERE/"dart-rig-skin-captures.json").read_text())
    with np.load(HERE.parents[2]/"fixtures/cesium-man/skin.npz") as mesh:
        scores={action:{b:check((HERE/row["inventory"]).parent,mesh) for b,row in builds.items()}
                for action,builds in matrix["actions"].items()}
    rows=[r for builds in scores.values() for rooms in builds.values() for r in rooms.values()]
    report=dict(rays=sum(r["wrist_rays"] for r in rows),hits=sum(r["skin_intersections"] for r in rows),
                worst_world_reconstruction_m=max(r["peak_reconstructed_hit_error_m"] for r in rows),
                worst_pixel_reprojection=max(r["peak_wrist_projection_error_px"] for r in rows),actions=scores)
    (HERE/"dart-rig-skin-wrist-check.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:v for k,v in report.items() if k!="actions"})


if __name__=="__main__":
    main()
