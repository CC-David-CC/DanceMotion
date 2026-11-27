"""Causal stereo shoulder/wrist association on single-dancer calibrated RGB poses."""
import argparse
from itertools import product
import json
import sys

import numpy as np
from confidence_view import bank, folders, read
from shoulder_crossing import digest

sys.path.insert(0,str(bank.parents[1]/"ensemble-pilot"))
from triangulation import triangulate

output = bank/"arm-association-predictions.json"


def candidate(points, cameras, swapped, previous):
    ordered = points.copy()
    for v, swap in enumerate(swapped):
        if swap:
            ordered[v,[0,2]] = ordered[v,[2,0]]
    # Track the shoulder relative to the same-side hip. The elbow provides
    # a second cue through changes in the two projected segment lengths.
    offset = ordered[:,0]-ordered[:,3]
    segments = np.linalg.norm(np.diff(ordered[:,:3],axis=1),axis=2)
    geometry = []
    worst = 0.
    cost = 2.*sum(swapped)
    for joint in (0,2):
        xyz = triangulate(list(zip(cameras, ordered[:,joint])))
        if xyz is None:
            return None
        for matrix,pixel in zip(cameras,ordered[:,joint]):
            p = matrix @ np.r_[xyz,1]
            error = np.linalg.norm(pixel-p[:2]/p[2])
            worst = max(worst,error)
            cost += error
        geometry.append(xyz)
    if previous is not None:
        last_offset,last_segments = previous
        cost += np.linalg.norm(offset-last_offset,axis=1).sum()
        cost += .25*np.abs(segments-last_segments).sum()
    return cost, dict(swaps=list(swapped),residual_px=float(worst),
                      height_cm=float(100*(geometry[1][2]-geometry[0][2]))), (offset,segments)


def view_records(folder, view):
    mapping = read(folder/"images.json")
    path = folder/"vitpose-native.json"
    native = read(path)
    detections = {}
    for row in native["rows"]:
        m = mapping[row["case"]]
        if m["view"] == view:
            detections[m["clip"],m["tick"]] = row["poses"]
    records = {}
    for clip in sorted({k[0] for k in detections}):
        for shot in read(folder/clip/"capture/scene.json")["shots"]:
            if shot["view"] == view:
                key = clip,shot["tick"]
                records[key] = shot,detections[key]
    assert records.keys() == detections.keys()
    return records,native["model_hashes"]


def predict(folder, companion=None):
    first_view = "front" if companion is None else "orbit"
    second_folder = folder if companion is None else companion
    first,weights = view_records(folder,first_view)
    second,other_weights = view_records(second_folder,"orbit")
    assert first.keys()==second.keys() and weights==other_weights
    rows = []
    for clip in sorted({k[0] for k in first}):
        ticks = sorted(k[1] for k in first if k[0]==clip)
        for side in (0,1):
            previous = None
            for tick in ticks:
                matrices,points = [],[]
                a,b = first[clip,tick],second[clip,tick]
                assert a[0]["source_tick"]==b[0]["source_tick"] and a[0]["time_s"]==b[0]["time_s"]
                for s,people in (a,b):
                    matrices.append(np.asarray(s["K"]) @ np.asarray(s["world_to_camera_cv"])[:3])
                    ids=np.array([5,7,9,11])+side
                    if len(people)==1 and np.min(np.asarray(people[0]["scores"])[ids])>=.2:
                        points.append(np.asarray(people[0]["points"])[ids])
                row=dict(clip=clip,side=side,tick=tick,raw=None,geometry_only=None,associated=None)
                if len(points)==2:
                    candidates=[]
                    for swaps in product((False,True),repeat=2):
                        result=candidate(np.asarray(points),matrices,swaps,previous)
                        if result is not None:
                            candidates.append(result)
                            if not any(swaps):
                                row["raw"]=result[1]
                    if candidates:
                        geometric = [candidate(np.asarray(points),matrices,c[1]["swaps"],None) for c in candidates]
                        row["geometry_only"] = min(geometric,key=lambda c:c[0])[1]
                        _,best,state=min(candidates,key=lambda c:c[0])
                        row["associated"]=best
                        if best["residual_px"]<=3:
                            previous=state
                rows.append(row)
    return dict(inputs=[dict(view=view,native_sha256=digest(base/"vitpose-native.json"))
                        for base,view in ((folder,first_view),(second_folder,"orbit"))],rows=rows)


def evaluate(layouts):
    result={}
    for name,data in layouts.items():
        folder=bank.parent/name
        counts={}
        for clip in sorted({r["clip"] for r in data["rows"]}):
            with np.load(folder/clip/"capture/mesh.npz") as f:
                xyz=f["xyz"][:,0]
            for row in data["rows"]:
                if row["clip"]!=clip:continue
                t,i=row["tick"],row["side"]
                h=100*(xyz[t,20+i,2]-xyz[t,16+i,2])
                for method in ("raw","geometry_only","associated"):
                    key="above" if h>0 else "at_or_below"
                    group=counts.setdefault(method,{}).setdefault(key,dict(total=0,correct=0,wrong=0,errors_cm=[]))
                    group["total"]+=1
                    answer=row[method]
                    if answer is None or answer["residual_px"]>3: continue
                    group["correct" if (answer["height_cm"]>0)==(h>0) else "wrong"]+=1
                    group["errors_cm"].append(abs(h-answer["height_cm"]))
        for phases in counts.values():
            for g in phases.values():
                e=g.pop("errors_cm")
                g["mae_cm"]=float(np.mean(e)) if e else None
        result[name]=counts
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["predict","evaluate"])
    args=parser.parse_args()
    if args.stage=="predict":
        data={str(f.relative_to(bank.parent)):predict(f) for f in folders}
        output.write_text(json.dumps(data,indent=2)+"\n")
    else:
        results=evaluate(read(output))
        (bank/"arm-association-results.json").write_text(json.dumps(dict(predictions_sha256=digest(output),layouts=results),indent=2)+"\n")
        for name,methods in results.items():
            print(name,methods)
