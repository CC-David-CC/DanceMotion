"""Freeze decisions on the ankle-corrected render and check intervals against realized poses."""
import argparse
import json
import numpy as np
from repetition_evidence import bank,predict,digest,read

folder=bank/"corrected-feet"
frozen=folder/"observer-intervals.json"
parser=argparse.ArgumentParser()
parser.add_argument("stage",choices=["predict","evaluate"])
args=parser.parse_args()
if args.stage=="predict":
    native=read(folder/"vitpose-native.json")
    assert native["manifest_sha256"]==digest(folder/"vitpose-inputs.json")
    assert native["model_hashes"]==read(bank/"camera-test/vitpose-native.json")["model_hashes"]
    frozen.write_text(json.dumps(predict(folder,"front",folder,"orbit"),indent=2)+"\n")
else:
    original=next(p for p in read(bank/"repetition-evidence.json") if
                  p["views"][0][:2]==["proportion-transfer-bank/camera-test","orbit"])
    run,=(bank/"raise-left-261126202").glob("*reach-taper*/motion.npz")
    with np.load(run) as f:
        positions=f["positions_y_up"]
        times=f["time_s"]
    rows=[]
    for arm in read(frozen)["arms"]:
        side=arm["side"]
        heights=positions[:,20+side,1]-positions[:,16+side,1]
        intervals=[]
        for samples in arm["intervals"]:
            lo,hi=[samples[i]["source_tick"] for i in (0,-1)]
            np.testing.assert_allclose(times[[lo,hi]],[samples[i]["time_s"] for i in (0,-1)])
            intervals.append(dict(start_s=float(times[lo]),end_s=float(times[hi]),camera_samples=len(samples),
                                  physics_samples=hi-lo+1,verified=bool(np.all(heights[lo:hi+1]>0))))
        old=next(a for a in original["arms"] if a["side"]==side)
        rows.append(dict(side=side,answer=arm["answer"],intervals=intervals,
                         previous_intervals=[[s[0]["time_s"],s[-1]["time_s"]] for s in old["intervals"]]))
    (folder/"observer-check.json").write_text(json.dumps(dict(predictions_sha256=digest(frozen),rows=rows),indent=2)+"\n")
    print(rows)
