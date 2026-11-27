"""Infer a body-relative correction from synchronized ViTPose landmarks and supplied cameras."""
from pathlib import Path
import json
import sys
import numpy as np

here=Path(__file__).resolve().parent
bank=here.parent
sys.path.insert(0,str(bank.parents[1]/"ensemble-pilot"))
from triangulation import triangulate

def read(path):
    return json.loads(path.read_text())

def observations(folder,clips,first=0):
    mapping=read(folder/"images.json")
    native=read(folder/"vitpose-native.json")
    frames={(m["clip"],m["view"],m["tick"]):r["poses"] for r in native["rows"] for m in [mapping[r["case"]]]}
    for clip in clips:
        shots=read(folder/clip/"capture/scene.json")["shots"]
        matrices={(s["view"],s["tick"]):np.array(s["K"])@np.array(s["world_to_camera_cv"])[:3] for s in shots}
        for shot in shots:
            tick=shot["tick"]
            if shot["view"]!="front" or tick<first:continue
            joints={}
            for joint in range(5,11):
                rays=[]
                for view in ("front","orbit"):
                    people=frames[clip,view,tick]
                    if len(people)==1 and people[0]["scores"][joint]>=.2:
                        rays.append((matrices[view,tick],people[0]["points"][joint]))
                joints[joint]=triangulate(rays) if len(rays)==2 else None
            for side in range(2):
                ids=[5+side,5+1-side,7+side,9+side]
                features=basis=scale=None
                if all(joints[k] is not None for k in ids):
                    shoulder,other,elbow,wrist=[joints[k] for k in ids]
                    axis=shoulder-other
                    scale=np.linalg.norm(axis[:2])
                    if scale>.05:
                        outward=np.r_[axis[:2]/scale,0.]
                        forward=np.cross([0,0,1],outward)*(1-2*side)
                        basis=np.column_stack([outward,forward,[0,0,1]])
                        features=np.r_[1.,(elbow-shoulder)@basis/scale,(wrist-shoulder)@basis/scale]
                yield clip,tick,side,joints[7+side],features,basis,scale

def predict(folder,clips,weights,first=0,gate_by_wrist=False):
    for clip,tick,side,elbow,x,basis,scale in observations(folder,clips,first):
        estimate=None if x is None else (elbow+basis@(x@weights)*scale).tolist()
        if gate_by_wrist:
            # x[-1] is vertical wrist displacement in horizontal shoulder spans.
            apply = x is not None and x[-1] >= -0.5
            if not apply:
                estimate = None if elbow is None else elbow.tolist()
        yield dict(clip=clip,tick=tick,side=side,**({"applied":bool(apply)} if gate_by_wrist else {}),raw=None if elbow is None else elbow.tolist(),corrected=estimate)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,help="Directory containing images.json, vitpose-native.json and clip camera records")
    parser.add_argument("clip",nargs="+")
    parser.add_argument("--first",type=int,default=0)
    parser.add_argument("--gate-by-wrist",action="store_true",help="Apply correction only for a wrist no more than half a shoulder span below its shoulder")
    args=parser.parse_args()
    with np.load(here/"weights.npz") as model:
        print(json.dumps(list(predict(args.folder,args.clip,model["weights"],args.first,args.gate_by_wrist))))
