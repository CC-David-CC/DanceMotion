"""Score fixed-camera and moving-camera wrist depths with identical image rays in each branch."""
from pathlib import Path
import json
import numpy as np
from score_raises import score

here=Path(__file__).resolve().parent
report={}
for side,archive in (("left",here.parents[1]/"dataset/prompt-studio/left-test-461/eight/packed.npz"),
                     ("right",here/"held-out.npz")):
    with np.load(archive) as f:
        wrist=20 if side=="left" else 21
        names=f["cameras"].tolist()
        cv=f["cv"]
        truth=np.einsum("rtca,ta->rtc",cv[...,2,:3],f["xyz"][:,wrist])+cv[...,2,3]
    methods={}
    reference=np.load(here/"orbit-heatmap"/f"{side}-camera.npy")
    for method in ("orbit-heatmap","standing-depth","projected-depth"):
        pred_path=here/method/f"{side}-camera.npy"
        pred=np.load(pred_path)
        np.testing.assert_array_equal(pred[...,:2],reference[...,:2])
        error=abs(pred[...,wrist,2]-truth)*100
        methods[method]=dict(depth_mae_cm=dict(zip(names,error.mean(axis=(0,1)).tolist())),
                             subsets=score(archive,pred_path,side))
    report[side]=methods
(here/"projected-depth/comparison.json").write_text(json.dumps(report,indent=2))
