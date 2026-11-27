"""Freeze camera-supported shoulder-crossing intervals and check their full-rate world trajectories."""
import argparse
import json
import numpy as np

from associate_arm import bank, view_records, digest, read
from shoulder_crossing import classify
from confidence_view import folders, reserved

frozen=bank/"repetition-evidence.json"


def predict(a,av,b,bv):
    first,weights=view_records(a,av)
    second,other_weights=view_records(b,bv)
    assert weights==other_weights and first.keys()==second.keys()
    records=[]
    for clip in sorted({c for c,t in first}):
        for side in (0,1):
            runs=[]
            current=[]
            for key in sorted(k for k in first if k[0]==clip):
                shot,people=first[key]
                other,others=second[key]
                assert shot["time_s"]==other["time_s"] and shot["source_tick"]==other["source_tick"]
                confirmed=classify(people,side) is True and classify(others,side) is True
                if not confirmed or (current and shot["time_s"]-current[-1]["time_s"]>.6):
                    current=[]
                if confirmed:
                    if not current:
                        runs.append(current)
                    current.append(dict(time_s=shot["time_s"],source_tick=shot["source_tick"],
                                        images=[str((p/clip/"capture"/v/f"{key[1]:04d}.png").relative_to(bank.parent))
                                                for p,v in ((a,av),(b,bv))]))
            sustained=[r for r in runs if len(r)>=2 and r[-1]["time_s"]-r[0]["time_s"]>=.19]
            records.append(dict(clip=clip,side=side,answer="yes" if sustained else "uncertain",
                                intervals=sustained))
    return dict(views=[[str(d.relative_to(bank.parent)),v,digest(d/"vitpose-native.json")] for d,v in ((a,av),(b,bv))],
                arms=records)


def evaluate(data):
    results=[]
    for pair in data:
        folder=bank.parent/pair["views"][0][0]
        for arm in pair["arms"]:
            clip=arm["clip"]
            if clip=="left-raise":
                source=next((bank/"raise-left-261126202").glob("*reach-taper*/motion.npz"))
            else:
                source=reserved/clip/"standing-controller-50hz-d450-world-arms2x/motion.npz"
            with np.load(source) as motion:
                time=motion["time_s"]
                positions=motion["positions_y_up"]
            side=arm["side"]
            height=positions[:,20+side,1]-positions[:,16+side,1]
            shots=[s for s in read(folder/clip/"capture/scene.json")["shots"] if s["view"]==pair["views"][0][1]]
            ticks=[s["source_tick"] for s in shots]
            np.testing.assert_allclose(time[ticks],[s["time_s"] for s in shots])
            with np.load(folder/clip/"capture/mesh.npz") as mesh:
                xyz=mesh["xyz"][:,0]
                np.testing.assert_allclose(height[ticks],xyz[:,20+side,2]-xyz[:,16+side,2],atol=1e-6)
            checked=[]
            for interval in arm["intervals"]:
                i,j=interval[0]["source_tick"],interval[-1]["source_tick"]
                checked.append(dict(start_s=float(time[i]),end_s=float(time[j]),
                                    all_frames_above=bool(np.all(height[i:j+1]>0)),frames=j-i+1))
            results.append(dict(views=pair["views"],clip=clip,side=side,ever_above=bool(height.max()>0),
                                answer=arm["answer"],verified_intervals=checked))
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["predict","evaluate"])
    args=parser.parse_args()
    if args.stage=="predict":
        pairs=[(f,"front",f,"orbit") for f in folders]
        pairs.extend([(folders[0],"orbit",folders[2],"orbit"),(reserved/"original-rig","orbit",reserved,"orbit")])
        frozen.write_text(json.dumps([predict(*pair) for pair in pairs],indent=2)+"\n")
    else:
        rows=evaluate(read(frozen))
        (bank/"repetition-evidence-evaluation.json").write_text(json.dumps(dict(predictions_sha256=digest(frozen),arms=rows),indent=2)+"\n")
        for r in rows:
            if r["ever_above"] or r["answer"]=="yes": print(r["views"][0][:2],r["clip"],r["side"],r["answer"],r["verified_intervals"])
