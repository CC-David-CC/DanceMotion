"""Learn local wrist appearance from training renders and refine the frozen RGB estimates."""
import argparse
import json

import cv2
import numpy as np

from benchmark import folder, source_id, standing
from triangulate import reconstruct

views=('front','oblique')
search=36


def frames(trial):
    video=cv2.VideoCapture(str(trial/'paired.mp4'))
    if not video.isOpened():
        raise OSError(trial)
    try:
        while True:
            ok,image=video.read()
            if not ok:
                break
            yield image
    finally:
        video.release()


def templates(trials,radius,joints=(20,21),stride=5):
    patches={(v,j):[] for v in range(2) for j in range(len(joints))}
    for trial in trials:
        cameras=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
        for t,image in enumerate(frames(trial)):
            if t%stride:
                continue
            for v,view in enumerate(views):
                for j,joint in enumerate(joints):
                    point=cameras[view]['pixels'][t][joint]
                    x,y=np.rint(point).astype(int)
                    if radius<=x<320-radius and radius<=y<320-radius:
                        x+=v*320
                        patches[v,j].append(image[y-radius:y+radius+1,x-radius:x+radius+1].copy())
    cv2.setRNGSeed(261126)
    bank={}
    for (v,j),items in patches.items():
        data=np.stack(items).reshape(len(items),-1).astype('float32')
        _,labels,centers=cv2.kmeans(data,12,None,(cv2.TERM_CRITERIA_MAX_ITER,30,0),1,cv2.KMEANS_PP_CENTERS)
        # Keep a real example nearest each center to preserve sharp local detail.
        chosen=[]
        for c,center in enumerate(centers):
            group=data[labels.ravel()==c]
            chosen.append(group[np.square(group-center).sum(axis=1).argmin()])
        bank[f'v{v}_w{j}']=np.array(chosen).astype('uint8').reshape(-1,2*radius+1,2*radius+1,3)
    return bank


def patch_scores(image,guess,bank,prior):
    radius=bank.shape[1]//2
    h,w=image.shape[:2]
    center=np.clip(np.rint(guess).astype(int),[radius,radius],[w-radius-1,h-radius-1])
    x,y=np.maximum(center-search-radius,0)
    right,bottom=np.minimum(center+search+radius+1,[w,h])
    region=image[y:bottom,x:right]
    score=np.maximum.reduce([cv2.matchTemplate(region,p,cv2.TM_CCORR_NORMED) for p in bank])
    yy,xx=np.indices(score.shape)
    score-=prior*((xx+x+radius-guess[0])**2+(yy+y+radius-guess[1])**2)/search**2
    return score,x+radius,y+radius


def refine(image,guess,bank,prior):
    score,x,y=patch_scores(image,guess,bank,prior)
    row,col=np.unravel_index(score.argmax(),score.shape)
    return [x+col,y+row]


def main():
    cv2.setNumThreads(2)
    with np.load(folder/'expanded-fusion-training-rows.npz') as training:
        trials=[standing/str(path) for path in training['trials']]
    ids={source_id(t.parent) for t in trials}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context',action='store_true')
    context=parser.parse_args().context
    prefix='wrist-context' if context else 'wrist-patch'
    radius,prior=(20,.4) if context else (8,.04)
    bank=templates(trials,radius)
    np.savez_compressed(folder/f'{prefix}-templates.npz',**bank)
    base=json.loads((folder/'expanded-async-fusion-results.json').read_text())
    results,arrays={},{}
    with np.load(folder/'expanded-async-fusion-evaluation.npz') as saved:
        for side,j in [('left',0),('right',1)]:
            skill='raise-'+side
            trial=standing/base['results'][skill+'_clean']['trial']
            assert source_id(trial.parent) not in ids
            camera=json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
            pixels=saved[skill+'_frozen_observer_pixels'].copy()
            n=0
            for t,image in enumerate(frames(trial)):
                for v in range(2):
                    for wrist in range(2):
                        guess=pixels[v,t,wrist+2]
                        guess[:]=refine(image[:,320*v:320*(v+1)],guess,bank[f'v{v}_w{wrist}'],prior)
                n+=1
            assert n==pixels.shape[1]
            arrays[skill+'_pixels']=pixels
            truth=saved[skill+'_truth_y_up_m'][:,j+2]
            for name in ('clean','front_delayed','oblique_delayed'):
                key=skill+'_'+name
                frame=saved[key+'_source_frames']
                valid=(frame>=0).all(axis=0)
                chosen={view:pixels[v,frame[v,valid],j+2] for v,view in enumerate(views)}
                xyz=reconstruct(chosen,camera)[:,[0,2,1]]
                xyz[:,2]*=-1
                before=saved[key+'_calibrated_y_up_m'][valid,j+2]
                err=np.linalg.norm(xyz-truth[valid],axis=1)
                results[key]=dict(paired_frames=int(valid.sum()),total_frames=n,
                    previous_mean_m=float(np.linalg.norm(before-truth[valid],axis=1).mean()),
                    refined_mean_m=float(err.mean()),refined_p95_m=float(np.percentile(err,95)))
                arrays[key+'_wrist_y_up_m']=xyz
                arrays[key+'_target_frames']=np.flatnonzero(valid)
    np.savez_compressed(folder/f'{prefix}-predictions.npz',**arrays)
    (folder/f'{prefix}-results.json').write_text(json.dumps(dict(radius_px=radius,prior=prior,training_hashes=sorted(ids),results=results),indent=2)+'\n')


if __name__=='__main__':
    main()
