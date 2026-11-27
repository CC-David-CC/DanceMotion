"""Pack one verified studio capture for calibrated low-resolution sequences."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def pack(folder):
    manifest=(folder/'studio/capture-50hz.json').read_bytes()
    receipt=json.loads((folder/'verified/studio-verification.json').read_text())
    assert hashlib.sha256(manifest).hexdigest()==receipt['manifest_sha256']
    rows=json.loads(manifest)
    cameras=sorted({r['camera'] for r in rows})
    n=receipt['frames_per_view']
    with np.load(folder/'geometry.npz') as geometry:
        xyz,t,names=(geometry[k] for k in ('xyz','time_s','joint_names'))
    rgb=np.empty((1,n,len(cameras),48,64,3),np.uint8)
    K=np.empty((*rgb.shape[:3],3,3))
    cv=np.empty((*rgb.shape[:3],3,4))
    px=np.empty((*rgb.shape[:3],len(names),2))
    seen=set()
    for row in rows:
        i=(0,row['tick'],cameras.index(row['camera']))
        assert i not in seen
        seen.add(i)
        path=folder/'studio'/row['image']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        with Image.open(path) as im:
            assert im.size==(384,288)
            rgb[i]=im.convert('RGB').resize((64,48),Image.Resampling.BOX)
        K[i]=row['K']
        cv[i]=np.asarray(row['world_to_camera_cv'])[:3]
        px[i]=np.asarray(row['joints_px'])/6
    assert len(seen)==n*len(cameras)==receipt['images']
    scaled=K.copy()
    scaled[...,:2,:]/=6
    dest=folder/'training.npz'
    tmp=dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp,rgb=rgb,K=K,K_rgb=scaled,cv=cv,joints_rgb_px=px,
                        xyz=xyz,time_s=t,joint_names=names,cameras=cameras,rooms=['studio'])
    tmp.replace(dest)


if __name__=='__main__':
    pack(Path(sys.argv[1]))
