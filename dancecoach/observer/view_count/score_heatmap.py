"""Compare pixel localization and calibrated reconstruction with the saved direct regressor."""
import sys
import json
from pathlib import Path
import numpy as np
from score_raises import score

here=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else here/"heatmap"
left=here.parents[1]/"dataset/prompt-studio/left-test-461/eight/packed.npz"
for side,archive,base in (("left",left,here/"both-raises/eight/predicted-camera-4.npy"),
                          ("right",here/"held-out.npz",here/"both-raises/mixed/right.npy")):
    uv=np.load(out/f"{side}-pixels.npy")
    pred=np.load(base)
    wrist=20 if side=="left" else 21
    with np.load(archive) as f:
        cameras=f["cameras"].tolist()
        K,cv,truth=f["K"],f["cv"],f["xyz"]
    # Convert the detector's pixel predictions to rays. Preserve baseline single-view depth.
    old_uv=(K[...,None,:,:] @ np.concatenate((pred[...,:2],np.ones_like(pred[...,2:])),axis=-1)[...,None])[...,:2,0]
    homogeneous=np.concatenate([uv,np.ones_like(uv[...,:1])],axis=-1)
    rays=np.linalg.solve(K[...,None,:,:],homogeneous[...,None])[...,0]
    pred[...,:2]=rays[...,:2]/rays[...,2:]
    combined=out/f"{side}-camera.npy"
    np.save(combined,pred)
    xyz_camera=np.einsum("rtcab,tjb->rtcja",cv[...,:3],truth)+cv[...,3][...,None,:]
    labels=np.einsum("rtcab,rtcjb->rtcja",K,xyz_camera)
    labels=labels[...,:2]/labels[...,2:]
    fields={}
    for name,observations in (("direct",old_uv),("heatmap",uv)):
        err=np.linalg.norm(observations[...,wrist,:]-labels[...,wrist,:],axis=-1)
        fields[name]={c:dict(mean_px=float(err[:,:,i].mean()),p95_px=float(np.percentile(err[:,:,i],95)))
                      for i,c in enumerate(cameras)}
    opposite = 41-wrist
    raised = truth[:,wrist,2] > truth[:,wrist-4,2]
    observed = uv[:,raised,:,wrist]
    intended_error = np.linalg.norm(observed-labels[:,raised,:,wrist],axis=-1)
    opposite_error = np.linalg.norm(observed-labels[:,raised,:,opposite],axis=-1)
    side_errors = {name:int((opposite_error[:,:,i]+10<intended_error[:,:,i]).sum())
                   for i,name in enumerate(cameras)}
    report=dict(raised_observations_per_camera=int(raised.sum())*len(cv),
                closer_to_opposite_wrist_by_over_10px=side_errors,pixel_errors=fields,subsets=score(archive,combined,side))
    (out/f"{side}-scores.json").write_text(json.dumps(report,indent=2)+"\n")
