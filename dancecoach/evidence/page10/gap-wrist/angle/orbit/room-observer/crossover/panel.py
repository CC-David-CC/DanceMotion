"""Show the same wrist and camera instant against both room appearances."""
import json
from pathlib import Path
import cv2
import numpy as np

here = Path(__file__).resolve().parent
out = here.parents[6]/"site/10/wrist-track"
rows = json.loads((out/"room-crossover.json").read_text())["results"]
for take,original in [("right912small","tile"),("wave914small","wood")]:
    tile,wood = [r["measurements"] for r in rows if r["take"]==take]
    tick = next(r["tick"] for r in tile if r["error_cm"]<=10 and r["tick"] not in {m["tick"] for m in wood})
    panels = []
    for style in ("tile","wood"):
        folder = here.parents[1]/take/"room" if style==original else here/take/style
        models = [np.load(here/m/f"pred-{take}-{style}.npz")["xy"][:,tick//10,5] for m in ("mixed","mirrored")]
        views = []
        for v,name in enumerate(("front","oblique")):
            im = cv2.imread(str(folder/"rgb"/name/f"frame-{tick+1:04}.png"))
            for model,color,radius in zip(models,[(40,240,255),(255,230,40)],[6,4]):
                cv2.circle(im,tuple(model[v].round().astype(int)),radius,color,1,cv2.LINE_AA)
            cv2.putText(im,f"{style} / {name} / tick {tick}",(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
            views.append(im)
        panels.append(np.hstack(views))
    assert cv2.imwrite(str(out/f"{take}-room-swap.jpg"),np.vstack(panels))
