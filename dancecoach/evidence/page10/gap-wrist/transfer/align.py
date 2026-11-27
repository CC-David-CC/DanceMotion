"""Select horizontal alignment against training images independently per view and tick."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import numpy as np

here=Path(__file__).resolve().parent
page=here.parents[1]
root=page.parents[1]
sys.path.insert(0,str(page))
from infer_wave_tracker import distances

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--black-border',action='store_true',help='Pad shifted images with black for the border stress test.')
args=parser.parse_args()
prefix='black-border' if args.black_border else 'aligned'

def translate(panels,dx):
    if dx==0:return panels
    shifted=np.empty_like(panels)
    if dx>0:
        shifted[:,:,:,dx:]=panels[:,:,:,:-dx]
        shifted[:,:,:,:dx]=0 if args.black_border else panels[:,:,:,:1]
    else:
        shifted[:,:,:,:dx]=panels[:,:,:,-dx:]
        shifted[:,:,:,dx:]=0 if args.black_border else panels[:,:,:,-1:]
    return shifted

offsets=range(-48,49,8)
variants=[0,-32,32,-17,41]
out={}
with np.load(page/'wave-kernel-with-raise-weights.npz') as model:
    for seed in (420,451):
        video=root/'site/10/wave-420-two-views-50hz.mp4' if seed==420 else page/f'wave-{seed}-50hz.mp4'
        # Decode full-resolution grayscale once. Keep unaligned estimates from
        # the same resampler as an explicit preprocessing control.
        raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf','select=not(mod(n\\,10))',
            '-fps_mode','passthrough','-pix_fmt','gray','-f','rawvideo','-'])
        panels=np.frombuffer(raw,np.uint8).reshape(-1,2,320,320)
        for dx in variants:
            observed=translate(panels,dx)
            for i,v in enumerate(('front','oblique')):
                residuals=[];estimates=[]
                for offset in offsets:
                    images=translate(observed[:,i:i+1],offset).reshape(-1,64,5,64,5)
                    x=images.mean(axis=(2,4),dtype=np.float32).reshape(-1,4096)/255
                    d=distances(x-model[v+'_center'],model[v+'_support'])
                    pts=(np.exp(-d/model[v+'_bandwidth'])@model[v+'_alpha']+model[v+'_bias']).reshape(-1,3,2)
                    pts[:,:,0]-=offset
                    estimates.append(pts)
                    residuals.append(d.min(axis=1))
                winner=np.argmin(residuals,axis=0)
                key=f'{seed}_{v}_{dx}'
                out[key+'_selected']=np.array(estimates)[winner,np.arange(len(winner))]
                out[key+'_offset']=np.array(offsets)[winner]
                out[key+'_unaligned']=estimates[offsets.index(0)]
np.savez_compressed(here/f'{prefix}-predictions.npz',**out)
base=json.loads((here/'results.json').read_text())
summary={}
with np.load(here/f'{prefix}-predictions.npz') as predictions:
    for key,r in base['results'].items():
        seed,view=key.split('_')
        cam=root/f'motiongpt/standing-set/candidates/right-wave-261125{seed}/standing-controller-50hz-d450/blender-views/calibration-and-joints.json'
        joints=np.asarray(json.loads(cam.read_text())['views'][view]['pixels'])[::10,[17,19,21]]
        truth=np.array(r['truth'])
        for dx in variants:
            target=joints+[dx,0]
            assert np.all((target>=0)&(target<320))
            for name in ('unaligned','selected'):
                k=f'{key}_{dx}_{name}'
                p=predictions[k]
                lengths=np.linalg.norm(np.diff(p,axis=1),axis=2)
                valid=np.isfinite(p).all(axis=(1,2)) & (lengths.min(axis=1)>=2) & ((p>=0)&(p<320)).all(axis=(1,2))
                calls=np.where(valid,np.sign(p[:,0,1]-p[:,2,1]),0)
                summary[k]=dict(frames=len(p),reported=int(valid.sum()),correct=int((truth==calls).sum()),
                    actually_above=int((truth>0).sum()),called_above=int((calls>0).sum()),correct_above=int(((truth>0)&(calls>0)).sum()),
                    mean_wrist_error_px=float(np.linalg.norm(p[valid,2]-target[valid,2],axis=1).mean()))
(here/f'{prefix}-results.json').write_text(json.dumps(dict(offsets=list(offsets),variants=variants,
    predictions_sha256=hashlib.sha256((here/f'{prefix}-predictions.npz').read_bytes()).hexdigest(),results=summary),indent=2)+'\n')
for dx in variants:
    for name in ('unaligned','selected'):
        rows=[r for k,r in summary.items() if k.endswith(f'_{dx}_{name}')]
        print(dx,name,sum(r['correct'] for r in rows),sum(r['correct_above'] for r in rows))
