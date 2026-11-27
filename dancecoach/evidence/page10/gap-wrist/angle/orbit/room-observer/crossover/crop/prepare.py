from pathlib import Path
from PIL import Image

here = Path(__file__).resolve().parent
orbit = here.parents[2]
for take,original in (("right912small","tile"),("wave914small","wood")):
    for room in ("tile","wood","speckled"):
        folder = orbit/take/"room" if room==original else here.parent/take/room
        if room=="speckled":
            folder = here.parent/"variation"/take/room
        for view in ("front","oblique"):
            destination = here/"inputs"/take/room/view
            destination.mkdir(parents=True,exist_ok=True)
            for frame in sorted((folder/"rgb"/view).glob("*.png")):
                if (int(frame.stem[6:])-1)%10==0:
                    with Image.open(frame) as im:
                        im.save(destination/frame.with_suffix(".jpg").name,quality=88)
