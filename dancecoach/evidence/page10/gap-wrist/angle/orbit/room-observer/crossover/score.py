"""Score the two frozen right-wrist predictions after each room appearance swap."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[6]
sys.path.insert(0,str(here.parent))
from view_error import projection
sys.path[:0] = [str(root/"motiongpt/ensemble-pilot/pair-confidence"),str(root/"motiongpt/ensemble-pilot")]
from observe import geometry

def score(folder, styles, verify_original=False):
    results = []
    for take,original in [("right912small","tile"),("wave914small","wood")]:
        rig = json.loads((here.parents[1]/take/"cameras.json").read_text())
        path = root/rig["trial"]/"motion.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == rig["motion_sha256"]
        with np.load(path) as m:
            np.testing.assert_allclose(m["time_s"],rig["time_s"])
            right = m["positions_y_up"][:,21][:,[0,2,1]]*[1,-1,1]
        for style in styles:
            preds = []
            for name in ("mixed","mirrored"):
                with np.load(folder/name/f"pred-{take}-{style}.npz") as d:
                    xy = d["xy"]
                if verify_original and style == original:
                    with np.load(here.parent/"textures"/name/f"pred-{take}-room.npz") as archived:
                        np.testing.assert_allclose(xy,archived["xy"],atol=.001,rtol=0)
                preds.append(xy[:,:,5])
            agree = np.linalg.norm(preds[0]-preds[1],axis=-1)<=4
            mean = np.mean(preds,axis=0)
            errors = []
            ticks = np.arange(0,len(right),10)
            assert agree.shape == (2,len(ticks))
            for i,t in enumerate(ticks):
                if not agree[:,i].all(): continue
                cameras = [projection(rig["views"][v],t) for v in ("front","oblique")]
                g = geometry(cameras,mean[:,i].astype(float),2)
                if g is not None:
                    errors.append(dict(tick=int(t),error_cm=float(100*np.linalg.norm(right[t]-g[0]))))
            results.append(dict(take=take,room=style,sampled=len(ticks),front=int(agree[0].sum()),
                                oblique=int(agree[1].sum()),paired=len(errors),
                                within_10cm=sum(e["error_cm"]<=10 for e in errors),measurements=errors))
    return results


if __name__ == "__main__":
    results = score(here, ("tile","wood"), verify_original=True)
    report = dict(method="Same source RGB foreground, camera matrices, tick and JPEG preprocessing within each take. Floor and walls change together. Both original conditions reproduce archived inputs and model outputs (0.001 pixel tolerance). Raw triangulation requires both models to agree within 4 pixels in each view. Correctness uses the realized MuJoCo wrist.",results=results)
    (root/"site/10/wrist-track/room-crossover.json").write_text(json.dumps(report,indent=2)+"\n")
    for r in results:
        print(*(r[k] for k in ("take","room","sampled","front","oblique","paired","within_10cm")))
