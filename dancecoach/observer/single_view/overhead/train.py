"""Fit matched RGB ridge heads, adding low-side examples from the same two motions."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from predict import feature

here=Path(__file__).resolve().parent
standing=here.parents[2]/'motiongpt/standing-set'
views=[]
inputs=[]
for side,seed in [('left',261125470),('right',261125471)]:
    src=standing/f'candidates/raise-{side}-{seed}'
    run=src/'standing-controller-50hz-d450-world-arms2x'
    video=run/'paired.mp4'
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-pix_fmt','rgb24','-f','rawvideo','-'])
    frames=np.frombuffer(raw,np.uint8).reshape(-1,320,640,3)
    dst=here/'training'/side
    cams=json.loads((run/'blender-views/calibration-and-joints.json').read_text())['views']
    low=json.loads((dst/'calibration-and-joints.json').read_text())['views']['low-side']
    for i,(name,cam) in enumerate([('front',cams['front']),('oblique',cams['oblique']),('low-side',low)]):
        if name=='low-side':
            x=[]
            for path in sorted(dst.glob('low-*.png')):
                with Image.open(path) as im: x.append(feature(im))
        else:
            x=[feature(Image.fromarray(f[:,320*i:320*(i+1)])) for f in frames]
        y=np.array(cam['pixels'])[:,[15,20]].reshape(-1,4)
        assert len(y)==len(x)
        views.append((name,x,y))
    inputs.append(dict(generation=src.name,native_sha256=hashlib.sha256((src/'motion.npz').read_bytes()).hexdigest(),video_sha256=hashlib.sha256(video.read_bytes()).hexdigest()))
for mode in ('baseline','added-low'):
    subset=[v for v in views if mode=='added-low' or v[0]!='low-side']
    x=np.concatenate([v[1] for v in subset])
    y=np.concatenate([v[2] for v in subset])
    center,bias=x.mean(0),y.mean(0)
    x-=center
    gram=x@x.T
    gram.flat[::len(gram)+1]+=.01
    coef=x.T@np.linalg.solve(gram,y-bias)
    path=here/(mode+'.npz')
    np.savez_compressed(path,center=center,bias=bias,coef=coef)
    (here/(mode+'-model.json')).write_text(json.dumps(dict(inputs=inputs,views=sorted(set(v[0] for v in subset)),samples=len(x),joints=['head joint 15','left wrist 20'],outputs='320x320 image-edge coordinates from top left',preprocessing='RGB 40x40 box filter, divide by 255',ridge=.01,weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2)+'\n')
