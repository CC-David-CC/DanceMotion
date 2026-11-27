"""Reproduce phone JPEG preprocessing and check it against the archived observer inputs."""
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
for take, original, swapped in [("right912small","tile","wood"),("wave914small","wood","tile")]:
    for style in (original, swapped):
        folder = here.parents[1]/take/"room" if style == original else here/take/style
        batches = []
        for view in ("front","oblique"):
            frames = sorted((folder/"rgb"/view).glob("*.png"))
            images = []
            for path in frames[::10 if style == original else 1]:
                buf = io.BytesIO()
                with Image.open(path) as im:
                    im.save(buf,format="JPEG",quality=88)
                gray = cv2.imdecode(np.frombuffer(buf.getvalue(),np.uint8),cv2.IMREAD_GRAYSCALE)
                images.append(cv2.resize(gray,(160,160),interpolation=cv2.INTER_AREA))
            batches.append(images)
        x = np.array(batches)
        with np.load(here.parent/f"input-{take}-room.npz") as old:
            assert old["x"].shape == x.shape
            if style == original:
                np.testing.assert_array_equal(x,old["x"])
        np.savez_compressed(here/f"input-{take}-{style}.npz",x=x)
