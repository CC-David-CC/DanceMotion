"""Select the view with the highest minimum landmark confidence, then evaluate held decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
from shoulder_crossing import bank, classify, digest, layouts

reserved = bank.parent / "clearance-bank/reserved-raises"
folders = [bank / name for name in layouts] + [reserved, reserved/"original-rig"]
answers_path = bank / "confidence-view-decisions.json"

def read(p):
    return json.loads(p.read_text())

def predict(folder):
    metadata = read(folder/"images.json")
    native = folder/"vitpose-native.json"
    views = {}
    for r in read(native)["rows"]:
        m = metadata[r["case"]]
        for side in (0,1):
            key = (m["clip"], m["tick"], side)
            pair = views.setdefault(key,{})
            assert m["view"] not in pair
            poses = r["poses"]
            label = classify(poses,side)
            confidence = min(poses[0]["scores"][j+side] for j in (5,9,11)) if len(poses)==1 else None
            pair[m["view"]] = dict(answer=label, confidence=confidence)
    decisions = []
    for (clip,tick,side),pair in sorted(views.items()):
        assert set(pair) == {"front","orbit"}
        eligible = [k for k,v in pair.items() if v["answer"] is not None]
        selected = max(eligible,key=lambda k:pair[k]["confidence"]) if eligible else None
        if len(eligible)==2 and pair["front"]["confidence"]==pair["orbit"]["confidence"] and pair["front"]["answer"]!=pair["orbit"]["answer"]:
            selected = None
        decisions.append(dict(clip=clip,tick=tick,side=side,views=pair,selected=selected,
                              answer=pair[selected]["answer"] if selected else None))
    return dict(native_sha256=digest(native),rows=decisions)

def evaluate(folder,record):
    assert record["native_sha256"]==digest(folder/"vitpose-native.json")
    groups = {}
    for clip in sorted({r["clip"] for r in record["rows"]}):
        with np.load(folder/clip/"capture/mesh.npz") as f:
            xyz=f["xyz"][:,0]
        for r in record["rows"]:
            if r["clip"]!=clip: continue
            tick,side = r["tick"],r["side"]
            above = bool(xyz[tick,20+side,2]>xyz[tick,16+side,2])
            front,orbit = (r["views"][k]["answer"] for k in ("front","orbit"))
            for name,answer in (("front",front),("orbit",orbit),("agreement",front if front==orbit else None),("selected",r["answer"])):
                key = f"{clip}/{'left' if side==0 else 'right'}/{'above' if above else 'at_or_below'}"
                count=groups.setdefault(key,{}).setdefault(name,dict(correct=0,wrong=0,abstain=0))
                count["abstain" if answer is None else "correct" if answer==above else "wrong"]+=1
    return groups

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["predict","evaluate"])
    args=parser.parse_args()
    if args.stage=="predict":
        data={str(f.relative_to(bank.parent)):predict(f) for f in folders}
        answers_path.write_text(json.dumps(data,indent=2)+"\n")
    else:
        result={k:evaluate(bank.parent/k,v) for k,v in read(answers_path).items()}
        report=dict(decisions_sha256=digest(answers_path),groups=result)
        (bank/"confidence-view-results.json").write_text(json.dumps(report,indent=2)+"\n")
        for k,groups in result.items():
            for g,v in groups.items():
                if g.endswith("/above"): print(k,g,v)
