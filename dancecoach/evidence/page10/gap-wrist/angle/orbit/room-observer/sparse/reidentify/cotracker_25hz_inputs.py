"""Stage every other source frame up to the final scored instant at JPEG quality 88."""
from pathlib import Path
import hashlib
from PIL import Image

here=Path(__file__).resolve().parent
for take in ('right912small','wave914small'):
    for view in ('front','oblique'):
        samples=here.parents[7]/'site/10/wrist-track'/take/view
        dest=here/'25hz'/take/view
        dest.mkdir(exist_ok=True,parents=True)
        frames=sorted((here.parents[2]/take/'room/rgb'/view).glob('*.png'))
        for tick in range(0,max(int(p.stem) for p in samples.glob('*.jpg'))+1,2):
            path=dest/f'{tick}.jpg'
            with Image.open(frames[tick]) as im:im.save(path,format='JPEG',quality=88)
            if tick%10==0:
                assert hashlib.sha256(path.read_bytes()).digest()==hashlib.sha256((samples/path.name).read_bytes()).digest()
