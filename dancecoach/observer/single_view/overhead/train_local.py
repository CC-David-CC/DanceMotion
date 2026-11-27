"""Learn two local heatmaps from the same 1,320 labeled baseline training images."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor
from localize import candidates,describe

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--elbow',action='store_true')
parser.add_argument('--quarter-turns',action='store_true')
parser.add_argument('--chain',action='store_true')
args=parser.parse_args()
if args.chain and (args.elbow or args.quarter_turns): parser.error('Use --chain alone')
if args.quarter_turns and not args.elbow:
    parser.error('Quarter-turn comparison requires the elbow-aware model')
joint_ids=[15,20,18] if args.elbow else [15,20]
mode='elbow-rotated' if args.quarter_turns else 'elbow-patches' if args.elbow else 'local-patches'
if args.chain:
    joint_ids=[15,20,18,16]
    mode='arm-chain'
    edge_counts=np.ones((2,512))
    scene_counts=np.ones(512)
standing=here.parents[2]/'motiongpt/standing-set'
features=[]
targets=[]
rng=np.random.default_rng(732)
images=0
def add(image,joints):
    global images
    rgb,y,x=candidates(image)
    if args.chain:
        bins=rgb.astype(int)//32
        bins=bins[:,:,0]*64+bins[:,:,1]*8+bins[:,:,2]
        scene_counts[:]+=np.bincount(bins.ravel(),minlength=512)/bins.size
        for edge,(prox,distal) in enumerate(((3,2),(2,1))):
            locations=joints[prox]+np.linspace(.15,.85,15)[:,None]*(joints[distal]-joints[prox])
            ix,iy=np.clip((locations/2).astype(int),0,159).T
            edge_counts[edge]+=np.bincount(bins[iy,ix],minlength=512)/len(ix)
    dist=((2*x[:,None]+1-joints[:,0])**2+(2*y[:,None]+1-joints[:,1])**2)
    keep=np.unique(np.r_[np.where(dist.min(1)<64)[0],rng.choice(len(x),min(96,len(x)),replace=False)])
    ys,xs=y[keep],x[keep]
    for _ in range(4 if args.quarter_turns else 1):
        features.append(describe(rgb,ys,xs))
        targets.append(np.exp(-dist[keep]/18))
        if args.quarter_turns:
            rgb=np.rot90(rgb)
            ys,xs=159-xs,ys
    images+=1

for side,seed in [('left',261125470),('right',261125471)]:
    run=standing/f'candidates/raise-{side}-{seed}/standing-controller-50hz-d450-world-arms2x'
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(run/'paired.mp4'),'-pix_fmt','rgb24','-f','rawvideo','-'])
    frames=np.frombuffer(raw,np.uint8).reshape(-1,320,640,3)
    cams=json.loads((run/'blender-views/calibration-and-joints.json').read_text())['views']
    for k,name in enumerate(('front','oblique')):
        labels=np.array(cams[name]['pixels'])[:,joint_ids]
        for f,joints in zip(frames,labels,strict=True):
            add(Image.fromarray(f[:,320*k:320*(k+1)]),joints)
    dst=here/'training'/side
    labels=np.array(json.loads((dst/'calibration-and-joints.json').read_text())['views']['low-side']['pixels'])[:,joint_ids]
    for path,joints in zip(sorted(dst.glob('low-*.png')),labels,strict=True):
        with Image.open(path) as im: add(im,joints)
x=np.concatenate(features)
model=ExtraTreesRegressor(n_estimators=24,max_depth=16,min_samples_leaf=4,max_features=.5,n_jobs=4,random_state=732)
model.fit(x,np.concatenate(targets))
arrays={k:[] for k in ('feature','left','right','threshold','value')}
offset=0
roots=[]
for est in model.estimators_:
    t=est.tree_
    roots.append(offset)
    value=t.value[:,:,0].copy()
    if args.elbow:
        # The difference of forest averages equals the average of leaf differences.
        value[:,1]-=.5*value[:,2]
    for key,a in [('feature',t.feature),('threshold',t.threshold),('value',value if args.chain else value[:,:2]),('left',t.children_left),('right',t.children_right)]:
        arrays[key].append(np.where(a>=0,a+offset,-1) if key in ('left','right') else a)
    offset+=t.node_count
path=here/(mode+'.npz')
extra={}
if args.chain:
    extra['edge_log_ratio']=np.clip(np.log((edge_counts/edge_counts.sum(1,keepdims=True))/(scene_counts/scene_counts.sum())),-4,3)
np.savez_compressed(path,roots=roots,**extra,**{k:np.concatenate(v) for k,v in arrays.items()})
metadata=json.loads((here/'added-low-model.json').read_text())
assert images==metadata['samples']
(here/((mode if args.elbow or args.chain else 'local')+'-model.json')).write_text(json.dumps(dict(inputs=metadata['inputs'],samples=images,views=metadata['views'],
    supervised_joints=joint_ids,quarter_turns=args.quarter_turns,elbow_score_penalty=.5 if args.elbow else 0,patch_samples=len(x),seed=732,trees=len(roots),method='Four joint heatmaps plus training color log-likelihood ratios along both left-arm segments. Decoder returns independent landmarks and a connected shoulder-elbow-wrist path.' if args.chain else 'Randomized regression trees score separate head and left-wrist heatmaps at foreground pixels using RGB offsets up to 26 native pixels. Each heatmap maximum supplies one center.',sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2)+'\n')
