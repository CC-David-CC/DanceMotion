"""Build the four-source training set and label-free evaluation image batches."""
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
here=Path(__file__).resolve().parent
angle=here.parents[1]
sys.path.insert(0,str(angle))
from train import capture,project,trial,source_id
parts=[16,17,18,19,20,21]
def gray(path):
    im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im,(160,160),interpolation=cv2.INTER_AREA)
if __name__=='__main__':
    samples=[];targets=[];sources=[]
    for seed in (481,482,483,453):
        t=trial(seed)
        with np.load(t/'motion.npz') as m:
            world=m['positions_y_up'][::5,parts][:,:,[0,2,1]]*[1,-1,1]
        for az in (0,90):
            folder=capture(seed,az)
            cams=json.loads((folder/'cameras.json').read_text())['views']
            for view,c in cams.items():
                if view=='front' and az==90:continue
                files=sorted((folder/'rgb'/view).glob('*.png'))
                assert len(files)==len(world)
                samples.extend(gray(p) for p in files)
                targets.extend(project(world,c))
                sources.append(dict(seed=seed,view=view,angle=az,count=len(files),motion=source_id(t.parent)))
    np.savez_compressed(here/'training.npz',x=np.stack(samples),xy=np.stack(targets).astype('float32'))
    root=angle.parents[3]
    for seed in (420,451,471):
        t=trial(seed) if seed!=471 else root/'motiongpt/standing-set/candidates/raise-right-261125471/standing-controller-50hz-d450-world-arms2x'
        assert source_id(t.parent) not in {s['motion'] for s in sources}
        for shirt in ('blue','green'):
            folder=here.parent/str(seed)/shirt/'rgb'
            batches=[np.stack([gray(p) for p in sorted((folder/view).glob('*.png'))]) for view in ('front','oblique')]
            np.savez_compressed(here/f'input-{seed}-{shirt}.npz',x=np.stack(batches))
    (here/'training.json').write_text(json.dumps(dict(sources=sources,joints=parts,training_sha256=hashlib.sha256((here/'training.npz').read_bytes()).hexdigest()),indent=2)+'\n')
