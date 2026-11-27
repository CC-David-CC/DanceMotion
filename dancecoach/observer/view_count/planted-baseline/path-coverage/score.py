"""Score both frozen models on the same original, diagnostic, and reserved camera tests."""
from pathlib import Path
import json
import hashlib
import numpy as np

here=Path(__file__).resolve().parent
root=here.parents[3]/"dataset/planted-capture"
reports=[]
for mode,folder in (("original","right-wave-261128184"),("orbit","orbit-test-wave-184"),("fresh","paths-991-right-wave-261128184")):
    with np.load(root/folder/"training.npz") as data:
        truth=data["xyz"]; group=data["group"].item()
        pixels=data["joints_rgb_px"][...,21,:]
        domain=((pixels>=0)&(pixels<[64,48])).all(axis=-1)
        for model in ("baseline","expanded"):
            run=here/f"{mode}-{model}"
            if model=="baseline" and mode!="fresh":run=here.parent/"camera-transfer"/("original" if mode=="original" else "orbits")
            pred=run/"recovered.npz"
            assert hashlib.sha256(pred.read_bytes()).hexdigest()==(run/"SHA256SUMS").read_text().split()[0]
            with np.load(pred) as out:
                assert out["group"].item()==group
                for k in ("cameras","rooms","time_s"):np.testing.assert_array_equal(out[k],data[k])
                uv_error=np.linalg.norm(out["uv_rgb"][...,21,:]-pixels,axis=-1)
                for n in (1,2,4):
                    estimates=out["world_m"][[len(str(s).split("+"))==n for s in out["subsets"]]]
                    e=np.linalg.norm(estimates-truth,axis=-1)*100
                    reports.append(dict(camera_test=mode,model=model,views=n,right_wrist_cm=float(e[...,21].mean()),
                        both_wrists_cm=float(e[...,20:22].mean()),all_joints_cm=float(e[...,[i for i in range(22) if i not in (13,14)]].mean()),
                        right_wrist_in_frame_fraction=float(domain.mean()),right_wrist_pixel_error_in_frame=float(uv_error[domain].mean())))
(here/"results.json").write_text(json.dumps(reports,indent=2)+"\n")
for r in reports:
    if r["views"]==2: print(r)
