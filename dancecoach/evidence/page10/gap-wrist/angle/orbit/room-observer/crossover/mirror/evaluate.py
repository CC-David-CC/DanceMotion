"""Freeze all candidate pairs and then evaluate selection and candidate availability."""
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np

here=Path(__file__).resolve().parent
orbit=here.parents[2]
root=here.parents[7]
sys.path.insert(0,str(root/"observer/single_view"))
from triangulate import reconstruct

def points(record):
    uv={}
    for name,side in (("native","right"),("mirror","left")):
        pose=record[name]
        assert pose["producer"]["model_sha256"]==record["native"]["producer"]["model_sha256"]
        assert pose["producer"]["code_sha256"]==record["native"]["producer"]["code_sha256"]
        pt=pose.get("points",{}).get(side+"_wrist")
        if pt is None or pose["detected_up_to_two"]!=1:continue
        xy=np.asarray(pt[:2])*pose["size"]
        if name=="mirror":xy[0]=pose["size"][0]-1-xy[0]
        uv[name]=xy
    return uv

vitpose=json.loads((here.parent/"crop/vitpose/detections.json").read_text())
independent={(r["take"],r["appearance"],r["view"],r["tick"]):r for r in vitpose["rows"]}

rows=[]
for take in ("right912small","wave914small"):
    rig=json.loads((orbit/take/"cameras.json").read_text())
    for room in ("tile","wood","speckled"):
        records=json.loads((here/f"{take}-{room}.json").read_text())
        for tick in range(0,len(rig["time_s"]),10):
            cams,xy={},{}
            for v,cam in rig["views"].items():
                ext=np.asarray(cam["world_to_camera"])
                cams[v]=dict(projection=cam["projection"],resolution=cam["resolution"],world_to_camera=ext[tick] if ext.ndim==3 else ext)
                xy[v]=points(records[f"{v}/frame-{tick+1:04d}.jpg"])
            hands={}
            for v in cams:
                second=independent[take,room,v,tick]
                assert second["sha256"]==records[f"{v}/frame-{tick+1:04d}.jpg"]["native_sha256"]
                if second["supplied"]:
                    hands[v]=np.asarray(second["supplied"][0]["keypoints"])[[9,10]]
            candidates=[]
            for front,oblique in itertools.product(xy["front"],xy["oblique"]):
                pix=dict(front=xy["front"][front],oblique=xy["oblique"][oblique])
                world=reconstruct(pix,cams)
                residual=[]
                for v,cam in cams.items():
                    q=np.asarray(cam["projection"])@cam["world_to_camera"]@np.r_[world,1.]
                    if q[3]<=0:break
                    uv=(1+q[:2]/q[3]*[1,-1])*np.asarray(cam["resolution"])/2
                    residual.append(float(np.linalg.norm(uv-pix[v])))
                if len(residual)==2 and max(residual)<=5:
                    # ViTPose can reverse the sides. Use it only to locate a wrist in each image.
                    distance=max((np.linalg.norm(hands[v]-pix[v],axis=1).min() for v in hands),default=None)
                    candidates.append(dict(front=front,oblique=oblique,xyz=world.tolist(),residual_px=max(residual),
                                           max_nearest_hand_px=float(distance) if len(hands)==2 else None))
            candidates.sort(key=lambda c:c["residual_px"])
            agrees=all(len(p)==2 and np.linalg.norm(p["native"]-p["mirror"])<=4 for p in xy.values())
            rows.append(dict(take=take,room=room,tick=tick,agrees=bool(agrees),candidates=candidates))

frozen=here/"decisions.json"
frozen.write_text(json.dumps(rows,separators=(",",":"))+"\n")
rows=json.loads(frozen.read_text())
summary=[]
for take in ("right912small","wave914small"):
    rig=json.loads((orbit/take/"cameras.json").read_text())
    motion=root/rig["trial"]/"motion.npz"
    assert hashlib.sha256(motion.read_bytes()).hexdigest()==rig["motion_sha256"]
    with np.load(motion) as m:
        np.testing.assert_allclose(rig["time_s"],m["time_s"])
        truth=m["positions_y_up"][:,21][:,[0,2,1]]*[1,-1,1]
        left=m["positions_y_up"][:,20][:,[0,2,1]]*[1,-1,1]
    for room in ("tile","wood","speckled"):
        group=[r for r in rows if (r["take"],r["room"])==(take,room)]
        methods={k:[] for k in ("native","agreement","selected","independently_supported","best_available")}
        for r in group:
            for c in r["candidates"]:
                c["error_cm"]=float(100*np.linalg.norm(truth[r["tick"]]-c["xyz"]))
                c["left_wrist_distance_cm"]=float(100*np.linalg.norm(left[r["tick"]]-c["xyz"]))
            errors=[c["error_cm"] for c in r["candidates"]]
            if errors:
                methods["selected"].append(errors[0])
                methods["best_available"].append(min(errors))
                supported=[c for c in r["candidates"] if c["max_nearest_hand_px"] is not None and c["max_nearest_hand_px"]<=10]
                if supported:
                    methods["independently_supported"].append(supported[0]["error_cm"])
            for c in r["candidates"]:
                if c["front"]==c["oblique"]=="native":
                    methods["native"].append(c["error_cm"])
                    if r["agrees"]:methods["agreement"].append(c["error_cm"])
        stats={k:dict(reported=len(e),within_10cm=sum(n<=10 for n in e)) for k,e in methods.items()}
        summary.append(dict(take=take,room=room,total=len(group),methods=stats))
        print(take,room,stats)
report=dict(method="One fixed and one moving calibrated camera. Synchronized 5 Hz samples. Native or reflected full-frame MediaPipe; positive depth and maximum 5px reprojection. Select smallest residual. Agreement requires native/reflected wrist within 4px in both cameras. Independent support additionally requires the proposed pixel in each view to lie within 10px of either ViTPose wrist in its frozen detector box. Best available is a reference-only upper bound among admitted candidates.",summary=summary,rows=rows)
(root/"site/10/wrist-track/mirror-transfer.json").write_text(json.dumps(report,indent=2)+"\n")
