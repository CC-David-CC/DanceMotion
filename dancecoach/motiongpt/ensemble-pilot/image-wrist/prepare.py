"""Make labelled training crops and RGB-only evaluation crops, keeping test labels outside inference."""
import sys
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

here=Path(__file__).resolve().parent
root=here.parent
physical='--physical' in sys.argv
output=here/'physical' if physical else here
output.mkdir(exist_ok=True)
rng=np.random.default_rng(731)
def crop(image,shoulder,hip,jitter):
    center=(shoulder+hip)/2
    scale=max(4.,np.linalg.norm(shoulder-hip))
    size=max(16,round(scale*4.7*(rng.uniform(.83,1.17) if jitter else 1.)))
    if jitter:center=center+rng.uniform(-.24,.24,2)*scale
    x,y=np.rint(center-size/2).astype(int)
    return np.asarray(image.crop((x,y,x+size,y+size)).resize((64,64),Image.Resampling.BILINEAR)),[int(x),int(y),size]

images=[]
targets=[]
sources=set()
folders=(root/'physical-training-scenes').glob('*/blender-shared') if physical else (root/'scenes').glob('*-10/blender-*')
for folder in sorted(folders):
    if folder.name not in ('blender-640','blender-shared'):continue
    report=json.loads((folder/'report.json').read_text())
    for track in report['tracks']:
        source=(root.parent/'standing-set'/track['source']) if physical else root/track['source']
        positions=np.load(source/'motion.npz')['positions_y_up']
        sources.add(hashlib.sha256(positions.tobytes()).hexdigest())
    for s in report['shots']:
        with Image.open(folder/s['path']) as raw,np.load(folder/(s['view']+'.npz')) as labels:
            frame,=np.flatnonzero(labels['ticks']==s['tick'])
            image=raw.convert('RGB')
            for p in labels['uv_px'][frame]:
                rgb,(x,y,size)=crop(image,p[[16,17]].mean(0),p[[1,2]].mean(0),True)
                images.append(rgb)
                targets.append((p[20:22]-[x,y])/size)
test_sources={t['native_positions_sha256'] for t in json.loads((root/'transfer-scenes/physical-six/scene.json').read_text())['tracks']}
assert sources.isdisjoint(test_sources) and len(test_sources)==6 and len(sources)==(3 if physical else 19)
if physical:
    assert len(images)==1620
    chosen=rng.choice(len(images),1600,replace=False)
    images=np.asarray(images)[chosen]
    targets=np.asarray(targets)[chosen]
np.savez_compressed(output/'train.npz',rgb=images,uv=np.float32(targets))
(output/'split.json').write_text(json.dumps(dict(train=sorted(sources),test=sorted(test_sources),training_crops=len(images)),indent=2)+'\n')
if physical:sys.exit(0)
for observer in ('transfer-observer','original-observer'):
    folder=root/observer
    frozen=json.loads((folder/'rgb-grid-frozen.json').read_text())
    mapping=json.loads((folder/'images.json').read_text())
    pixels=[]
    keys=[]
    for k,poses in frozen['rows'].items():
        with Image.open(root/mapping[k]) as raw:
            image=raw.convert('RGB')
            for i,pose in enumerate(poses):
                groups=[[pose[s+'_'+j] for s in ('left','right') if s+'_'+j in pose] for j in ('shoulder','hip')]
                if sum(map(len,groups))<3:continue
                rgb,box=crop(image,*[np.mean(g,axis=0) for g in groups],False)
                pixels.append(rgb)
                keys.append([k,i,box])
    np.savez_compressed(here/(observer+'.npz'),rgb=pixels)
    (here/(observer+'.json')).write_text(json.dumps(keys)+'\n')
