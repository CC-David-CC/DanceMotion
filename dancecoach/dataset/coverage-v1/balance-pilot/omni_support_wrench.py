"""Check the ground pressure required by the fitted reference, independent of the feedback controller."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

from omni_alignment import HERE, MOTION


def wrench(model,data,acceleration):
    # Free joint translation uses world axes; free joint angular acceleration is body-local.
    mj.mj_forward(model,data)
    data.qacc[:] = acceleration
    needed = np.zeros(model.nv)
    mj.mj_rne(model,data,1,needed)
    pelvis = model.body("body_pelvis").id
    force = needed[:3]
    moment = data.xmat[pelvis].reshape(3,3)@needed[3:6] + np.cross(data.xpos[pelvis],force)
    return force,moment


def cop(force,moment):
    return np.array([-moment[1],moment[0]])/force[2]


def sole_vertices(model,side):
    pieces = {}
    for i in range(model.ngeom):
        if model.geom(i).name.startswith("sole_"+side+"_"):
            assert model.geom_type[i]==mj.mjtGeom.mjGEOM_MESH
            mesh = model.geom_dataid[i]
            a = model.mesh_vertadr[mesh]
            pieces[i] = model.mesh_vert[a:a+model.mesh_vertnum[mesh]]
    assert pieces
    return pieces


def check_solver(model):
    # Independently sum native contact forces/moments at the same simulated instant.
    data=mj.MjData(model)
    data.qvel[:3]=[.03,.02,-.02]
    data.qvel[3:6]=[.05,-.03,.01]
    local=np.empty(6)
    max_force=max_moment=0.
    checked=0
    for _ in range(200):
        mj.mj_forward(model,data)
        acceleration=data.qacc.copy()
        actual_force=np.zeros(3)
        actual_moment=np.zeros(3)
        for i,c in enumerate(data.contact):
            if model.geom("floor").id not in c.geom:
                continue
            mj.mj_contactForce(model,data,i,local)
            sign=1 if c.geom[0]==model.geom("floor").id else -1
            force=sign*c.frame.reshape(3,3).T@local[:3]
            actual_force+=force
            actual_moment+=np.cross(c.pos,force)+sign*c.frame.reshape(3,3).T@local[3:]
        required_f,required_m=wrench(model,data,acceleration)
        if actual_force[2]>20:
            max_force=max(max_force,float(np.linalg.norm(required_f-actual_force)))
            max_moment=max(max_moment,float(np.linalg.norm(required_m-actual_moment)))
            checked+=1
        mj.mj_step(model,data)
    weight = model.body_mass.sum()*np.linalg.norm(model.opt.gravity)
    height = model.qpos0[2]
    assert checked>=100 and max_force<1e-5*weight and max_moment<1e-5*weight*height,(checked,max_force,max_moment)
    return dict(loaded_steps=checked,max_force_difference_N=max_force,max_moment_difference_Nm=max_moment)


def assess(model,qs,t,side,hold):
    data=mj.MjData(model)
    pelvis=model.body("body_pelvis").id
    pieces=sole_vertices(model,side)
    rows=[]
    for stride in (1,2,4):
        central=[]
        static=[]
        com_from_shoe=[]
        positive=[]
        for i in np.flatnonzero((t>=hold[0])&(t<hold[1])):
            if i<stride or i+stride>=len(t):
                continue
            dt=t[i+stride]-t[i]
            data.qpos[:]=qs[i]
            forward=np.empty(model.nv)
            backward=np.empty_like(forward)
            mj.mj_differentiatePos(model,forward,dt,qs[i],qs[i+stride])
            mj.mj_differentiatePos(model,backward,dt,qs[i],qs[i-stride])
            data.qvel[:]=(forward-backward)/2
            force,moment=wrench(model,data,(forward+backward)/dt)
            points=np.concatenate([verts@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g] for g,verts in pieces.items()])
            planes=ConvexHull(points[:,:2]).equations
            def signed_excess(xy):
                return float(np.max(planes[:,:2]@xy+planes[:,2]))
            positive.append(bool(force[2]>0))
            if force[2]>0:
                central.append(signed_excess(cop(force,moment)))
            data.qvel[:]=0
            f,m=wrench(model,data,np.zeros(model.nv))
            np.testing.assert_allclose(cop(f,m),data.subtree_com[pelvis,:2],atol=1e-8)
            static.append(signed_excess(cop(f,m)))
            com_from_shoe.append(cop(f,m)-(points[:,:2].min(axis=0)+points[:,:2].max(axis=0))/2)
        rows.append(dict(derivative_half_window_s=float(dt),source_ticks=len(positive),positive_normal_ticks=sum(positive),
                         pressure_outside_stance_foot_ticks=int((np.array(central)>0).sum()),peak_facet_excess_cm=100*max(central),
                         median_facet_excess_cm=100*float(np.median(central)),static_COM_outside_ticks=int((np.array(static)>0).sum()),
                         static_peak_facet_excess_cm=100*max(static),
                         median_COM_minus_shoe_box_center_xy_cm=(100*np.median(com_from_shoe,axis=0)).tolist()))
    return rows


if __name__=="__main__":
    from omni_timing_check import markers
    trials=json.loads((HERE/"omni-alignment/results-chest0.6.json").read_text())
    results=[]
    for trial in trials:
        src=HERE/trial["source"]
        source=np.load(src/"motion.npz")["positions_y_up"]
        fps=json.loads((src/"generation.json").read_text())["fps"]
        t=np.arange(len(source))/fps
        side=src.parent.name.split("-")[0]
        free=int(side=="left")
        hold,=markers(t,source[:,[7+free,10+free],1],1/fps)["spans_s"]
        model=mj.MjModel.from_xml_path(str(MOTION/trial["controllers"]["neck_and_chest"]["trial"]/"actuated_model.xml"))
        a=HERE/"omni-alignment"/src.name/"ik-contacts-head/trajectory.npz"
        qs=np.load(a)["source_qpos"]
        assert len(qs)==len(t)
        results.append(dict(source=trial["source"],source_sha256=trial["source_sha256"],rig_sha256=trial["rig_sha256"],
                            fitted_path=str(a.relative_to(HERE)),requested_hold_s=hold,solver_check=check_solver(model),
                            derivative_checks=assess(model,qs,t,side,hold)))
    (HERE/"omni-alignment/support-wrench.json").write_text(json.dumps(results,indent=2)+"\n")
