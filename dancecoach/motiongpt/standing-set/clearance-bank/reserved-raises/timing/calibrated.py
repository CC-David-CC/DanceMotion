"""Compare calibrated stereo against the frozen fusion head at identical capture times."""
import json
from pathlib import Path
import sys
import numpy as np
from crossings import crossing_events, read

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[3]/"ensemble-pilot"))
from triangulation import triangulate

def reconstruct(matrices,pixels):
    points=[triangulate(list(zip(matrices,pair))) for pair in zip(*pixels)]
    if any(p is None for p in points):
        return None
    return np.array(points)

def height(points):
    return (points[2,2]-points[0,2])/np.linalg.norm(np.diff(points,axis=0),axis=1).sum()

frozen=[]
for window in ("timing","descent"):
    folder=here.parent/window
    rgb=read(folder/"vitpose-predictions.json")["rows"]
    mapping=read(folder/"images.json")
    ids={(m["clip"],m["view"],m["tick"]):key for key,m in mapping.items()}
    for clip in sorted({m["clip"] for m in mapping.values()}):
        shots=read(folder/clip/"capture/scene.json")["shots"]
        cams={(s["tick"],s["view"]):np.array(s["K"])@np.array(s["world_to_camera_cv"])[:3] for s in shots}
        for side in ("left","right"):
            rows=[]
            for shot in shots:
                tick=shot["tick"]
                if shot["view"]!="front" or tick<5: continue
                mats=[];pixels=[]
                for view in ("front","orbit"):
                    poses=rgb[ids[clip,view,tick]]
                    names=[side+"_"+j for j in ("shoulder","elbow","wrist")]
                    if len(poses)==1 and all(k in poses[0] for k in names):
                        mats.append(cams[tick,view])
                        pixels.append([poses[0][k] for k in names])
                points=reconstruct(mats,pixels) if len(mats)==2 else None
                src=shot["source_tick"]
                rows.append(dict(tick=tick,now=src,evidence_tick=src,estimate=None if points is None else height(points),
                                 pixels=pixels if len(mats)==2 else None,world_m=None if points is None else points.tolist()))
            frozen.append(dict(window=window,clip=clip,side=side,events=crossing_events(rows),rows=rows))
(here/"calibrated-frozen.json").write_text(json.dumps(frozen))
results=[]
for group in frozen:
    window,clip,side=(group[k] for k in ("window","clip","side"))
    capture=here.parent/window/clip/"capture"
    world=np.load(capture/"mesh.npz")["xyz"][:,0]
    joints=np.array([16,18,20])+int(side=="right")
    uv=[np.load(capture/(v+"-targets.npy"))[:,0,joints] for v in ("front","orbit")]
    shots=read(capture/"scene.json")["shots"]
    cams={(s["tick"],s["view"]):np.array(s["K"])@np.array(s["world_to_camera_cv"])[:3] for s in shots}
    baseline={r["now"]:r for r in read(here.parent/window/"frozen.json") if r["clip"]==clip and
              r["side"]==side and r["delay_ticks"]==0 and r["policy"]=="latest"}
    pixel_errors=[];oracle=[];joint_errors=[];stereo_errors=[];baseline_errors=[];truth=[]
    for r in group["rows"]:
        i=r["tick"]
        actual=world[i,joints]
        ideal=reconstruct([cams[i,v] for v in ("front","orbit")],[view[i] for view in uv])
        oracle.extend(np.linalg.norm(ideal-actual,axis=1))
        truth.append((r["now"],height(actual)>0))
        other=baseline[r["now"]]["estimate"]
        if r["estimate"] is not None and other is not None:
            pixel_errors.append(np.linalg.norm(np.array(r["pixels"])-[view[i] for view in uv],axis=2))
            joint_errors.append(np.linalg.norm(r["world_m"]-actual,axis=1))
            stereo_errors.append(abs(r["estimate"]-height(actual)))
            baseline_errors.append(abs(other-height(actual)))
    reference=[(t,"up" if state else "down") for (_,prev),(t,state) in zip(truth,truth[1:]) if prev!=state]
    hits=sum(any(e["start_tick"]<t<=e["end_tick"] and e["direction"]==d for e in group["events"]) for t,d in reference)
    results.append(dict(window=window,clip=clip,side=side,reference=reference,matches=hits,events=group["events"],
                        paired_frames=len(stereo_errors),stereo_mae=float(np.mean(stereo_errors)),
                        baseline_mae=float(np.mean(baseline_errors)),joint_mean_errors_m=np.mean(joint_errors,axis=0).tolist(),
                        mean_pixel_errors_front_orbit=np.mean(pixel_errors,axis=0).tolist(),oracle_max_m=max(oracle)))
(here/"calibrated-results.json").write_text(json.dumps(results,indent=2))
print(sum(r["matches"] for r in results),sum(len(r["events"]) for r in results),np.mean([r["stereo_mae"] for r in results]),np.mean([r["baseline_mae"] for r in results]),max(r["oracle_max_m"] for r in results))
