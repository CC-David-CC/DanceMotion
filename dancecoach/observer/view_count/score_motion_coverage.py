"""Compare all view subsets at equal training budgets and fixed image observations."""
from pathlib import Path
import json
import numpy as np
from score_raises import score

here=Path(__file__).resolve().parent
out=here/"motion-coverage"
report={}
for count in (2,4,8):
    results={}
    for side,archive in (("left",here.parents[1]/"dataset/prompt-studio/left-test-461/eight/packed.npz"),
                         ("right",here/"held-out.npz")):
        pred=out/str(count)/f"{side}-camera.npy"
        np.testing.assert_array_equal(np.load(pred)[...,:2],np.load(here/"orbit-heatmap"/f"{side}-camera.npy")[...,:2])
        results[side]=score(archive,pred,side)
    report[count]=results
(out/"scores.json").write_text(json.dumps(report,indent=2))
