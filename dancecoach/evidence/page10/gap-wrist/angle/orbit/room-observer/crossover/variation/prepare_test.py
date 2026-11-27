"""Render the withheld room at the registered ticks and encode phone-like inputs."""
import io
import os
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
orbit = here.parents[2]
for take in ("right912small","wave914small"):
    out = here/take/"speckled"
    subprocess.run([sys.executable,str(orbit/"right912small/room.py"),"--capture",str(orbit/take),
                    "--appearance","speckled","--output",str(out),"--stride","10"],check=True,
                   env={**os.environ,"OPENBLAS_NUM_THREADS":"1"})
    panels = []
    for view in ("front","oblique"):
        images = []
        for path in sorted((out/"rgb"/view).glob("*.png")):
            buf = io.BytesIO()
            with Image.open(path) as im:
                im.save(buf,format="JPEG",quality=88)
            gray = cv2.imdecode(np.frombuffer(buf.getvalue(),np.uint8),cv2.IMREAD_GRAYSCALE)
            images.append(cv2.resize(gray,(160,160),interpolation=cv2.INTER_AREA))
        panels.append(images)
    np.savez_compressed(here/f"input-{take}-speckled.npz",x=np.stack(panels))
