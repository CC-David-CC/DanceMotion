"""Track both projected wrist candidates at 50 Hz from one unlabeled stereo anchor."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

here=Path(__file__).resolve().parent
orbit=here.parents[3]
sys.path.insert(0,str(here.parents[1]))
from score import projection,root
sys.path.insert(0,str(orbit/"room-observer"))
from view_error import triangulate

cv2.setNumThreads(1)
baseline=json.loads((here/"wrist-links.json").read_text())
decisions={}
for key,frames in baseline.items():
    take,room=key.split("/")
    capture=orbit/take
    if room==("tile" if take=="right912small" else "wood"):
        folder=capture/"room"
    else:
        folder=here.parents[1]/("variation" if room=="speckled" else "")/take/room
    rig=json.loads((capture/"cameras.json").read_text())
    samples={f["tick"]:f for f in frames if "uv" in f}
    anchor=min(samples)
    views=("front","oblique")
    uv=np.asarray([samples[anchor]["uv"][v] for v in views],np.float32)
    def read(tick):
        path=f"frame-{tick+1:04}.png"
        images=[cv2.imread(str(folder/"rgb"/v/path),cv2.IMREAD_GRAYSCALE) for v in views]
        if any(im is None for im in images):raise ValueError(f"Missing {key} tick {tick}")
        return images
    # Keep detector-to-detector identity links even when a local image patch is lost.
    order={anchor:0}
    for f in frames:
        if f.get("previous_tick") in order:
            order[f["tick"]]=order[f["previous_tick"]]^f["flip"]
    previous=read(anchor)
    records=[dict(tick=anchor,world=samples[anchor]["world"],source="anchor")]
    stop_reason=None
    for tick in range(anchor+1,len(rig["time_s"])):
        if tick in order:
            f=samples[tick]
            uv=np.asarray([f["uv"][v] for v in views],np.float32)
            world=np.asarray(f["world"])
            if order[tick]:
                uv=uv[:,::-1].copy()
                world=world[::-1]
            records.append(dict(tick=tick,world=world.tolist(),source="sparse identity link"))
            previous=read(tick)
            continue
        if previous is None:continue
        current=read(tick)
        predicted=[]
        for i,v in enumerate(views):
            pts=uv[i].reshape(2,1,2)
            params=dict(winSize=(15,15),maxLevel=2)
            moved,ok,_=cv2.calcOpticalFlowPyrLK(previous[i],current[i],pts,None,**params)
            back,reverse,_=cv2.calcOpticalFlowPyrLK(current[i],previous[i],moved,None,**params)
            if (not ok.all() or not reverse.all() or np.linalg.norm(back-pts,axis=-1).max()>1 or
                    not ((moved>=0)&(moved<320)).all()):break
            predicted.append(moved[:,0])
        if len(predicted)!=2:
            stop_reason=dict(tick=tick,reason="optical flow lost")
            previous=None
            continue
        uv=np.asarray(predicted)
        source="flow"
        if tick in samples:
            detected=np.asarray([samples[tick]["uv"][v] for v in views],np.float32)
            costs=[float(np.linalg.norm(uv-d,axis=-1).max()) for d in (detected,detected[:,::-1])]
            if min(costs)<=12 and abs(costs[0]-costs[1])>=4:
                uv=detected if costs[0]<costs[1] else detected[:,::-1].copy()
                source="detector refresh"
        cams=[projection(rig["views"][v],tick) for v in views]
        world=np.array([triangulate(cams,uv[:,j]) for j in range(2)])
        residual=0.
        for i,cam in enumerate(cams):
            projected=np.column_stack([world,np.ones(2)]) @ cam.T
            if (projected[:,2]<=0).any():
                residual=float("inf")
                break
            residual=max(residual,np.linalg.norm(projected[:,:2]/projected[:,2,None]-uv[i],axis=1).max())
        if residual>5:
            stop_reason=dict(tick=tick,reason="two-view disagreement")
            previous=None
            continue
        records.append(dict(tick=tick,world=world.tolist(),source=source))
        previous=current
    decisions[key]=dict(records=records,last_flow_loss=stop_reason)
frozen=here/"flow-wrist-links.json"
frozen.write_text(json.dumps(decisions,separators=(",",":"))+"\n")
comparison=json.loads((root/"site/10/wrist-track/correction/scores.json").read_text())
rows=[]
for key,data in json.loads(frozen.read_text()).items():
    take,room=key.split("/")
    rig=json.loads((orbit/take/"cameras.json").read_text())
    path=root/rig["trial"]/"motion.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==rig["motion_sha256"]
    with np.load(path) as m:
        np.testing.assert_allclose(rig["time_s"],m["time_s"])
        truth=m["positions_y_up"][:,[20,21]][:,:,[0,2,1]]*[1,-1,1]
    first,*later=data["records"]
    r=int(np.linalg.norm(np.array(first["world"])-truth[first["tick"],1],axis=1).argmin())
    checks=[]
    for frame in later:
        xyz=np.asarray(frame["world"])[[1-r,r]]
        target=truth[frame["tick"]]
        errors=np.linalg.norm(xyz-target,axis=1)
        other=np.linalg.norm(xyz-target[::-1],axis=1)
        checks.append(dict(tick=frame["tick"],right_cm=float(100*errors[1]),left_cm=float(100*errors[0]),
                           right_side=bool(errors[1]<other[1]),both_sides=bool((errors<other).all()),source=frame["source"]))
    fixed=[c for c in checks if c["tick"]%10==0]
    old=next(row for row in comparison["rows"] if (row["take"],row["room"])==(take,room))
    assert first["tick"]==old["anchor_tick"]
    row=dict(take=take,room=room,eligible=old["later_samples"],baseline_reported=old["linked"],baseline_good=old["within_10cm"],
             reported=len(fixed),right_within_10cm=sum(c["right_cm"]<=10 for c in fixed),
             right_side=sum(c["right_side"] for c in fixed),both_sides=sum(c["both_sides"] for c in fixed),
             last_flow_loss=data["last_flow_loss"],checks=fixed,full_rate_samples=len(checks))
    rows.append(row)
    print(take,room,*(row[k] for k in ("reported","right_within_10cm","right_side","both_sides","eligible")),data["last_flow_loss"])
report=dict(method="One reference-assisted side assignment at the first stereo anchor, excluded from scoring. Track both wrists in both images at 50 Hz. Require forward/backward flow within 1px and positive-depth stereo reprojection within 5px. Refresh from a 5Hz detector pair if within 12px and alternative assignment costs at least 4px more. After flow loss, resume only from a detector link traceable to the original anchor. Compare at the same 5Hz samples as the prior method.",rows=rows)
(root/"site/10/wrist-track/correction/flow-scores.json").write_text(json.dumps(report,indent=2)+"\n")
