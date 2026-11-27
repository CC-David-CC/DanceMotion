"""Fit arm-length-normalized wrist height from two RGB poses and freeze transfer predictions."""
import argparse
import hashlib
import json

import numpy as np
from confidence_view import folders, read
from shoulder_crossing import bank, digest

clearance = bank.parent/"clearance-bank"
training = clearance/"raise-training-expansion"
bundle = bank/"paired-elevation.npz"
frozen = bank/"paired-elevation-decisions.json"


def features(poses, side):
    if len(poses) != 1:
        return None
    pose = poses[0]
    ids = np.array([5,7,9,11])+side
    conf = np.asarray(pose["scores"])[ids]
    shoulder,elbow,wrist,hip = np.asarray(pose["points"])[ids]
    torso = np.linalg.norm(shoulder-hip)
    if min(conf)<.2 or torso<2:
        return None
    return [(shoulder[1]-wrist[1])/torso, (shoulder[1]-elbow[1])/torso,
            np.linalg.norm(shoulder-elbow)/torso, np.linalg.norm(elbow-wrist)/torso,
            float(min(conf))]


def inputs(folder):
    mapping = read(folder/"images.json")
    groups = {}
    for row in read(folder/"vitpose-native.json")["rows"]:
        item = mapping[row["case"]]
        for side in (0,1):
            key = item["clip"],item["tick"],side
            groups.setdefault(key,{})[item["view"]] = features(row["poses"],side)
    for key,views in sorted(groups.items()):
        assert views.keys()=={"front","orbit"}
        if None in views.values():
            yield key,None
        else:
            # Give both camera orders identical meaning, using apparent arm length.
            ordered = sorted(views.values(),key=lambda v:(v[2]+v[3], *v))
            yield key,np.asarray(ordered).ravel()


def source_hash(path):
    with np.load(path) as f:
        return hashlib.sha256(np.ascontiguousarray(f["positions_y_up"],dtype="<f8").tobytes()).hexdigest()


def train():
    data = {}
    source_hashes = set()
    X,Y = [],[]
    for (clip,tick,side),x in inputs(training):
        if clip not in data:
            scene = read(training/clip/"capture/scene.json")
            seed = scene["source"]["seed"]
            source = (clearance/f"clearance-{seed}" if clip.startswith("clearance") else training/f"raise-training-{seed}")/"motion.npz"
            source_hashes.add(source_hash(source))
            with np.load(training/clip/"capture/mesh.npz") as f:
                data[clip] = f["xyz"][:,0]
        if x is None:
            continue
        arm = data[clip][tick,[16+side,18+side,20+side]]
        y = (arm[-1,2]-arm[0,2])/np.linalg.norm(np.diff(arm,axis=0),axis=1).sum()
        X.append(x)
        Y.append(y)
    X,Y = np.array(X),np.array(Y)
    center,scale = X.mean(0),X.std(0).clip(.001)
    Z=(X-center)/scale
    weights=np.linalg.solve(Z.T@Z+np.eye(Z.shape[1]),Z.T@(Y-Y.mean()))
    np.savez(bundle,weights=weights,center=center,scale=scale,bias=Y.mean(),observations=len(Y),
             source_hashes=sorted(source_hashes),training_predictions_sha256=digest(training/"vitpose-native.json"))


def estimate_height(model,x):
    return None if x is None else float((x-model["center"])/model["scale"]@model["weights"]+model["bias"])


def predict():
    data={}
    with np.load(bundle) as model:
        for folder in folders:
            rows=[]
            for (clip,tick,side),x in inputs(folder):
                y=estimate_height(model,x)
                rows.append(dict(clip=clip,tick=tick,side=side,height_arm_lengths=y,
                                 answer=None if y is None or abs(y)<=.1 else y>0))
            data[str(folder.relative_to(bank.parent))]=rows
    frozen.write_text(json.dumps(dict(model_sha256=digest(bundle),layouts=data),indent=2)+"\n")


def evaluate():
    records=read(frozen)
    assert records["model_sha256"]==digest(bundle)
    with np.load(bundle) as model:
        trained=set(model["source_hashes"])
    prior=read(bank/"confidence-view-decisions.json")
    results={}
    for key,rows in records["layouts"].items():
        folder=bank.parent/key
        baseline={(r["clip"],r["tick"],r["side"]):r["answer"] for r in prior[key]["rows"]}
        counts={}
        for clip in sorted({r["clip"] for r in rows}):
            source=(bank/"raise-left-261126202" if clip=="left-raise" else clearance/"reserved-raises"/clip)/"motion.npz"
            assert source_hash(source) not in trained
            with np.load(folder/clip/"capture/mesh.npz") as f:
                xyz=f["xyz"][:,0]
            for r in rows:
                if r["clip"]!=clip:continue
                t,i=r["tick"],r["side"]
                above=bool(xyz[t,20+i,2]>xyz[t,16+i,2])
                for method,ans in (("confidence",baseline[clip,t,i]),("learned",r["answer"])):
                    group=counts.setdefault(method,{}).setdefault("above" if above else "at_or_below",[0,0,0])
                    group[2 if ans is None else int(ans!=above)]+=1
        results[key]=counts
    output=dict(columns=["correct","wrong","abstain"],decisions_sha256=digest(frozen),layouts=results)
    (bank/"paired-elevation-results.json").write_text(json.dumps(output,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["train","predict","evaluate"])
    args=parser.parse_args()
    {"train":train,"predict":predict,"evaluate":evaluate}[args.stage]()
