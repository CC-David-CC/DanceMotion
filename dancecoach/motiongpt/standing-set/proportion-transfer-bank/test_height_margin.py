"""Calibrate an empirical error margin by weighting each generated source equally."""
import argparse
import json
from collections import defaultdict

import numpy as np

from associate_arm import bank, digest, predict, read
from learn_elevation import clearance, training, source_hash

calibration = bank/"height-margin-calibration.json"
decisions = bank/"height-margin-decisions.json"
inputs = ["arm-association-predictions.json","oblique-pair-predictions.json"]


def save(path,data):
    path.write_text(json.dumps(data,indent=2)+"\n")


def heights(folder):
    with np.load(folder/"capture/mesh.npz") as f:
        xyz=f["xyz"][:,0]
    return 100*(xyz[:,20:22,2]-xyz[:,16:18,2])


def calibrate():
    observations=predict(training)["rows"]
    errors=defaultdict(list)
    for clip in sorted({r["clip"] for r in observations}):
        src=read(training/clip/"capture/scene.json")["source"]
        seed=src["seed"]
        source=(clearance/f"clearance-{seed}" if clip.startswith("clearance") else training/f"raise-training-{seed}")/"motion.npz"
        key=source_hash(source)
        h=heights(training/clip)
        for r in observations:
            answer=r["associated"]
            if r["clip"]==clip and answer and answer["residual_px"]<=3:
                errors[key].append(abs(answer["height_cm"]-h[r["tick"],r["side"]]))
    # Weighted empirical quantile. Repeated renders of one trajectory share its weight.
    ranked=sorted((e,1/(len(errors)*len(values))) for values in errors.values() for e in values)
    index=np.searchsorted(np.cumsum([w for _,w in ranked]),.90)
    save(calibration,dict(percentile=.90,margin_cm=ranked[index][0],
                         samples_by_source={k:len(v) for k,v in errors.items()},
                         calibration_inputs_sha256=digest(training/"vitpose-native.json")))


def freeze():
    margin=read(calibration)["margin_cm"]
    records=[]
    for filename in inputs:
        for layout,data in read(bank/filename).items():
            for r in data["rows"]:
                candidate=r["associated"]
                h=candidate["height_cm"] if candidate and candidate["residual_px"]<=3 else None
                records.append(dict(filename=filename,layout=layout,clip=r["clip"],tick=r["tick"],side=r["side"],
                                    height_cm=h,answer=None if h is None or abs(h)<=margin else h>0))
    save(decisions,dict(calibration_sha256=digest(calibration),
                        input_hashes={name:digest(bank/name) for name in inputs},rows=records))


def evaluate():
    frozen=read(decisions)
    assert frozen["calibration_sha256"]==digest(calibration)
    profile=read(calibration)
    summaries={}
    cache={}
    for r in frozen["rows"]:
        folder=bank.parent/r["layout"]/r["clip"]
        if folder not in cache:
            path=(bank/"raise-left-261126202" if r["clip"]=="left-raise" else clearance/"reserved-raises"/r["clip"])/"motion.npz"
            assert source_hash(path) not in profile["samples_by_source"]
            cache[folder]=heights(folder)
        h=cache[folder][r["tick"],r["side"]]
        above=h>0
        key=r["filename"]+" / "+r["layout"]
        group=summaries.setdefault(key,{}).setdefault("above" if above else "at_or_below",
                dict(total=0,raw_correct=0,raw_wrong=0,retained_correct=0,retained_wrong=0,inside_margin=0))
        group["total"]+=1
        if r["height_cm"] is not None:
            group["raw_correct" if (r["height_cm"]>0)==above else "raw_wrong"]+=1
            group["inside_margin"]+=int(abs(r["height_cm"]-h)<=profile["margin_cm"])
        if r["answer"] is not None:
            group["retained_correct" if r["answer"]==above else "retained_wrong"]+=1
    save(bank/"height-margin-results.json",dict(decisions_sha256=digest(decisions),layouts=summaries))
    print(profile)
    for k,v in summaries.items():print(k,v["above"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["calibrate","freeze","evaluate"])
    args=parser.parse_args()
    {"calibrate":calibrate,"freeze":freeze,"evaluate":evaluate}[args.stage]()
