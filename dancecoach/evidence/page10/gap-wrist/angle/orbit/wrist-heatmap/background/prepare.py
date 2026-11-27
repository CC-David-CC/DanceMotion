"""Change only stage pixels before the original grayscale downsampling."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

here=Path(__file__).resolve().parent
mixed=here.parent/'mixed'
angle=here.parents[2]
rng=np.random.default_rng(261125915)
rows=json.loads((mixed/'training.json').read_text())['sources']
bank=np.load(mixed/'training.npz')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--texture-output',type=Path)
texture_output=parser.parse_args().texture_output
output=texture_output or here
pattern_rng=np.random.default_rng(261125916)
yy,xx=np.mgrid[:320,:320]
images=[]
manifest=[]
for r in rows:
    if 'phrase' in r:
        folder=mixed/'renders'/r['phrase']/str(r['angle'])/'rgb'/r['view']
        files=[folder/f'frame-{i+1:04d}.png' for i in r['ticks']]
    else:
        folder=angle/('481-angle0' if r['angle']==0 else '481')/'rgb'/r['view']
        files=sorted(folder.glob('*.png'))
    assert len(files)==r['count']
    for path in files:
        bgr=cv2.imread(str(path))
        def gray():
            return cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),(160,160),interpolation=cv2.INTER_AREA)
        # libpng grayscale decode used by original preprocessing can differ by 1.
        assert np.abs(gray().astype(int)-bank['x'][len(images)]).max()<=2
        shade=int(rng.choice([0,193,rng.integers(5,250),rng.integers(5,250)]))
        textured=texture_output is not None and pattern_rng.random()<.75
        if textured:
            # Independent floor and wall patterns, with changing slopes and contrast.
            surfaces=[]
            for _ in range(2):
                pitch=pattern_rng.uniform(10,90)
                a=xx/pitch+yy*pattern_rng.uniform(-.025,.025)
                b=yy/pattern_rng.uniform(12,100)+xx*pattern_rng.uniform(-.015,.015)
                tiles=(np.floor(a)+np.floor(b))%2
                grain=np.sin(a*2*np.pi+pattern_rng.uniform(-3,3))
                surfaces.append(pattern_rng.uniform(45,205)+pattern_rng.uniform(-40,40)*tiles+
                                pattern_rng.uniform(-16,16)*grain-20*((a%1)<.04))
            texture=np.where(yy>pattern_rng.uniform(120,260)+xx*pattern_rng.uniform(-.1,.1),*surfaces)
            mask=np.all(bgr==[201,195,188],axis=-1)
            bgr[mask]=np.uint8(np.clip(texture[mask],0,255))[:,None]
        elif shade!=193:
            bgr[np.all(bgr==[201,195,188],axis=-1)]=shade
        destination=output/'panels'/f'{len(images):04d}.png'
        destination.parent.mkdir(exist_ok=True)
        assert cv2.imwrite(str(destination),bgr)
        im=cv2.imread(str(destination),cv2.IMREAD_GRAYSCALE)
        images.append(cv2.resize(im,(160,160),interpolation=cv2.INTER_AREA))
        manifest.append(dict(source=str(path.relative_to(angle)),shade=shade,textured=textured))
np.savez_compressed(output/'training.npz',x=np.stack(images),xy=bank['xy'])
(output/'panels.json').write_text(json.dumps(manifest)+'\n')
