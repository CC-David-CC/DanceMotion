"""Track the rendered material at each elbow and identify surfaces on its camera ray."""
from pathlib import Path
import json
import numpy as np

here = Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text())

asset = np.load(here.parents[4]/"fixtures/cesium-man/skin.npz")
rest, faces, weights, heads = [asset[k] for k in ("vertices","faces","weights","heads")]
names = list(asset["names"])
def elbow_section(elbow):
    # Slice the rest mesh through the pivot along the bisector of the arm links.
    upper = heads[elbow]-heads[elbow-1]
    fore = heads[elbow+1]-heads[elbow]
    normal = upper/np.linalg.norm(upper)+fore/np.linalg.norm(fore)
    signed = (rest-heads[elbow])@normal
    arm = weights[:,elbow-1:elbow+2].sum(axis=1)
    triangles = faces[(arm[faces].min(axis=1)>.8) & (signed[faces].min(axis=1)<0) & (signed[faces].max(axis=1)>0)]
    segments = []
    for tri in triangles:
        edges=[]
        for a,b in zip(tri,np.roll(tri,-1)):
            if (signed[a]>0)!=(signed[b]>0):
                edges.append((a,b,signed[a]/(signed[a]-signed[b])))
        assert len(edges)==2
        segments.append(edges)
    return segments

def center(vertices,segments):
    ends=np.array([[vertices[a]+alpha*(vertices[b]-vertices[a]) for a,b,alpha in seg] for seg in segments])
    return np.average(ends.mean(axis=1),axis=0,weights=np.linalg.norm(ends[:,1]-ends[:,0],axis=1))

def first_hit(camera,point,vertices):
    direction = point-camera
    tri = vertices[faces]
    edge1,edge2=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    cross=np.cross(direction,edge2)
    det=np.einsum("ij,ij->i",edge1,cross)
    valid=abs(det)>1e-12
    inv=np.divide(1,det,out=np.zeros_like(det),where=valid)
    delta=camera-tri[:,0]
    u=inv*np.einsum("ij,ij->i",delta,cross)
    perp=np.cross(delta,edge1)
    v=inv*(perp@direction)
    t=inv*np.einsum("ij,ij->i",edge2,perp)
    idx=np.flatnonzero(valid & (u>=0) & (v>=0) & (u+v<=1) & (t>0))
    if not len(idx):
        return None
    i=idx[t[idx].argmin()]
    bary=np.array([1-u[i]-v[i],u[i],v[i]])
    return bary@rest[faces[i]],names[np.argmax(bary@weights[faces[i]])]

rows=[]
for window in ("timing","descent"):
    folder=here.parent/window
    poses=read(folder/"vitpose-predictions.json")["rows"]
    ids={(m["clip"],m["view"],m["tick"]):k for k,m in read(folder/"images.json").items()}
    for run in read(here.parent/"results.json"):
        if not run["qualified"]: continue
        clip=f"reserved-{run['seed']}"
        side=run["side"]
        elbow=names.index("Skeleton_arm_joint_L__3_" if side=="left" else "Skeleton_arm_joint_R__2_")
        seg=elbow_section(elbow)
        cap=folder/clip/"capture"
        with np.load(cap/"mesh.npz") as mesh:
            verts=mesh["vertices"][:,0]
            pivots=mesh["xyz"][:,0,18+int(side=="right")]
            assert np.array_equal(faces,mesh["faces"])
        for shot in read(cap/"scene.json")["shots"]:
            i,view=shot["tick"],shot["view"]
            if i<5:continue
            E=np.array(shot["world_to_camera_cv"])
            K=np.array(shot["K"])
            camera=np.linalg.inv(E)[:3,3]
            point=center(verts[i],seg)
            q=K@(E[:3,:3]@point+E[:3,3])
            pixel=q[:2]/q[2]
            projected=K@(E[:3,:3]@pivots[i]+E[:3,3])
            person=poses[ids[clip,view,i]]
            obs=person[0].get(side+"_elbow") if len(person)==1 else None
            hit=first_hit(camera,point,verts[i])
            rows.append(dict(window=window,clip=clip,side=side,view=view,tick=shot["source_tick"],
                             section_offset_m=np.linalg.norm(point-pivots[i]),
                             section_offset_px=np.linalg.norm(pixel-projected[:2]/projected[2]),
                             detected_error_px=None if obs is None else np.linalg.norm(pixel-obs),
                             section_pixel=pixel.tolist(),pivot_pixel=(projected[:2]/projected[2]).tolist(),detected_pixel=obs,
                             hit_bone=None if hit is None else hit[1],
                             hit_rest_distance_m=None if hit is None else np.linalg.norm(hit[0]-heads[elbow])))
(here/"skin-alignment.json").write_text(json.dumps(rows,indent=2))
for k in ("section_offset_m","section_offset_px","detected_error_px"):
    vals=[r[k] for r in rows if r[k] is not None]
    print(k,len(vals),np.mean(vals),max(vals))
for local in (True,False):
    g=[r for r in rows if r["hit_rest_distance_m"] is not None and (r["hit_rest_distance_m"]<=.06)==local]
    print("local",local,len(g),np.mean([r["detected_error_px"] for r in g if r["detected_error_px"] is not None]))
