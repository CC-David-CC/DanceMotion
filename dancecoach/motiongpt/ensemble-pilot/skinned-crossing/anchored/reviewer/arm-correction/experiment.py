"""Fit a reflected-image ridge arm head on the original orbit source pair."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

here=Path(__file__).resolve().parent
repo=here.parents[2]
sys.path.insert(0,str(here.parent))
from camera_clearance import world_reading, read

# Coordinates in a torso-scaled crop, output left then right, shoulder/elbow/wrist.
coco=[5,7,9,6,8,10]
skeleton=[16,18,20,17,19,21]


def features(image, pose, flip=False):
    p=np.array(pose['points'])
    center=p[[11,12]].mean(axis=0)
    size=np.linalg.norm(center-p[[5,6]].mean(axis=0))
    if size<8 or not np.isfinite(size):
        return None
    half=2.7*size
    crop=image.transform((24,24),Image.Transform.EXTENT,(*list(center-half),*list(center+half)),Image.Resampling.BILINEAR)
    uv=(p[coco]-center)/size
    if flip:
        crop=ImageOps.mirror(crop)
        uv=uv[[3,4,5,0,1,2]]*[-1,1]
    gray=np.array(crop,dtype=float)/255
    return np.r_[1.,uv.ravel(),gray.ravel()-gray.mean()],center,size,uv


def predictions(folder):
    return read(folder/'carry/predictions.json')['rows']


def match(poses,tap):
    eligible=[i for i,p in enumerate(poses) if np.linalg.norm(np.array(p['points'])[[11,12]].mean(axis=0)-tap)<=15]
    return eligible[0] if len(eligible)==1 else None


def train():
    folder=repo/'orbit'
    feat=[]; labels=[]
    for row in predictions(repo):
        if row['case']!='orbit':
            continue
        view,t=row['view'],row['tick']
        ref=np.load(folder/(view+'-targets.npy'),mmap_mode='r')[t]
        with Image.open(folder/view/f'{t:04d}.png') as src:
            im=src.convert('L')
        for person in ref:
            i=match(row['poses'],person[[1,2]].mean(axis=0))
            if i is None:
                continue
            for flip in (False,True):
                f=features(im,row['poses'][i],flip)
                if f is None:
                    continue
                x,c,size,uv=f
                y=(person[skeleton]-c)/size
                if flip:
                    y=y[[3,4,5,0,1,2]]*[-1,1]
                feat.append(x);labels.append((y-uv).ravel())
    X,Y=np.stack(feat),np.stack(labels)
    # Fixed regularization in normalized torso units; no evaluation-set fit.
    w=np.linalg.solve(X.T@X+10*np.eye(X.shape[1]),X.T@Y)
    np.savez_compressed(here/'head.npz',weights=w,examples=len(X))
    return w


def freeze(w,case):
    folder=repo/'anchored/placement'
    out=[]
    for row in predictions(folder):
        if row['case']!=case:
            continue
        t,v=row['tick'],row['view']
        with Image.open(folder/case/v/f'{t:04d}.png') as src:
            im=src.convert('L')
        corrected=[]
        for pose in row['poses']:
            f=features(im,pose)
            if f is None:
                corrected.append(None)
                continue
            x,c,size,uv=f
            corrected.append(((uv+(x@w).reshape(6,2))*size+c).tolist())
        out.append(dict(tick=t,view=v,corrected=corrected))
    path=here/(case+'-frozen.json')
    path.write_text(json.dumps(out))


def score(case,prediction_suffix='-frozen.json'):
    folder=repo/'anchored/placement'
    base={(r['tick'],r['view']):r['poses'] for r in predictions(folder) if r['case']==case}
    frozen={(r['tick'],r['view']):r['corrected'] for r in read(here/(case+prediction_suffix))}
    shots=read(folder/case/'scene.json')['shots']
    cams={(s['tick'],s['view']):np.array(s['K'])@np.array(s['world_to_camera_cv'])[:3] for s in shots}
    views=('front','orbit')
    targets={v:np.load(folder/case/(v+'-targets.npy')) for v in views}
    xyz=np.load(folder/case/'mesh.npz')['xyz']
    records=[]
    for t,people in enumerate(xyz):
        for person,j in enumerate(people):
            for side,idx in [('left',0),('right',3)]:
                truth=bool(j[skeleton[idx+2],2]>j[skeleton[idx],2])
                arrays={k:[] for k in ('baseline','corrected')}
                errors={k:{} for k in arrays}
                for view in views:
                    target=targets[view][t,person]
                    key=t,view
                    i=match(base[key],target[[1,2]].mean(axis=0))
                    if i is None or frozen[key][i] is None:
                        continue
                    pose=base[key][i]; ids=coco[idx:idx+3]
                    pts=np.array(pose['points'])[ids]
                    if min(pose['scores'][n] for n in [*ids,11,12])<.2 or not ((pts>=0)&(pts<[640,480])).all() or np.linalg.norm(np.diff(pts,axis=0),axis=1).min()<2:
                        continue
                    for method,arm in [('baseline',pts),('corrected',np.array(frozen[key][i])[idx:idx+3])]:
                        arrays[method].append(arm)
                        errors[method][view]=float(np.linalg.norm(arm[2]-target[skeleton[idx+2]]))
                reading={k:world_reading([cams[t,v] for v in views],arms) if len(arms)==2 else None for k,arms in arrays.items()}
                records.append(dict(tick=t,person=person,side=side,truth=truth,reading=reading,wrist_error_px=errors))
    return records


if __name__=='__main__':
    ids=lambda f:{t['native_positions_sha256'] for t in read(f/'scene.json')['tracks']}
    training=ids(repo/'orbit')
    for case in ('stand','wave'):
        assert training.isdisjoint(ids(repo/'anchored'/case))
    w=train()
    for case in ('stand','wave'):
        freeze(w,case)
    data={case:score(case) for case in ('stand','wave')}
    result=dict(training_source_hashes=sorted(training),head_sha256=hashlib.sha256((here/'head.npz').read_bytes()).hexdigest(),records=data)
    (here/'evaluation.json').write_text(json.dumps(result))
    from collections import Counter
    for case,rows in data.items():
        for method in ('baseline','corrected'):
            print(case,method,Counter((r['truth'],r['reading'][method]) for r in rows),
                {v:round(float(np.median([r['wrist_error_px'][method][v] for r in rows if v in r['wrist_error_px'][method]])),2) for v in ('front','orbit')})
