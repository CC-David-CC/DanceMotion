"""Test whether the source color box excludes either landmark or changes raise classification."""
import json
import numpy as np
from shoulder_crossing import bank, predict, evaluate, digest

def read(path):
    return json.loads(path.read_text())

comparison = {}
for layout in ("camera-test","camera-test-wider"):
    root = bank / layout
    full = root / "full-frame"
    predict(full)
    inputs = read(root / "vitpose-inputs.json")
    expanded = read(full / "vitpose-inputs.json")
    assert len(inputs) == len(expanded) == 116
    for orig,new in zip(inputs,expanded,strict=True):
        assert orig["case"] == new["case"] and orig["sha256"] == new["sha256"]
        assert new["boxes"] == [[0,0,640,480]]
    for folder in (root,full):
        data = read(folder/"vitpose-native.json")
        assert data["manifest_sha256"] == digest(folder/"vitpose-inputs.json")
    assert data["model_hashes"] == read(root/"vitpose-native.json")["model_hashes"]
    capture=root/"left-raise/capture"
    with np.load(capture/"mesh.npz") as mesh:
        xyz=mesh["xyz"][:,0]
    above=xyz[:,20,2]>xyz[:,16,2]
    projection={v:np.load(capture/(v+"-targets.npy"))[:,0] for v in ("front","orbit")}
    margins={v:[] for v in projection}
    for row in inputs:
        view,suffix=row["case"].split("-")
        t=int(suffix.split(".")[0])
        if above[t]:
            x,y,w,h=row["boxes"][0]
            points=projection[view][t,[16,20]]
            margins[view].append(float(np.minimum(points-[x,y],[x+w,y+h]-points).min()))
    outcome=dict(min_shoulder_or_wrist_margin_inside_original_box_px={v:min(m) for v,m in margins.items()},
                 original=evaluate(root)["counts"],full_frame=evaluate(full,root)["counts"])
    associations={}
    raw={r["case"]:r["poses"] for r in json.loads((root/"vitpose-native.json").read_text())["rows"]}
    for view in projection:
        direct=[]
        reversed_pair=[]
        for t in np.flatnonzero(above):
            poses=raw[f"{view}-{t:04d}.png"]
            if len(poses)!=1:
                continue
            predicted=np.array(poses[0]["points"])[[5,9]]
            expected=projection[view][t,[16,20]]
            direct.append(np.linalg.norm(predicted-expected,axis=1))
            reversed_pair.append(np.linalg.norm(predicted-expected[::-1],axis=1))
        associations[view]=dict(count=len(direct),both_closer_to_other_landmark=int(np.all(
            np.asarray(reversed_pair)<direct,axis=1).sum()),median_shoulder_wrist_px=np.median(direct,axis=0).tolist(),
            median_reversed_shoulder_wrist_px=np.median(reversed_pair,axis=0).tolist())
    outcome["original_association_above"]=associations
    comparison[layout]=outcome
    print(layout,outcome)
(bank/"full-frame-comparison.json").write_text(json.dumps(comparison,indent=2)+"\n")
