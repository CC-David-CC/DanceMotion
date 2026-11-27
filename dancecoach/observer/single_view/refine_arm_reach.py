"""Refine shoulder, elbow and wrist pixels using source-disjoint RGB patch templates."""
import argparse
import hashlib
import json

import cv2
import numpy as np

from arm_size_benchmark import joints, sources
from PIL import Image
from body_size_transfer import first_training_frame,frame_geometry
from benchmark import folder, source_id, standing
from triangulate import reconstruct
from refine_wrist_pixels import frames as video_frames, patch_scores, templates, views

def fundamental(cameras):
    matrices=[]
    for view in views:
        cam=cameras[view]
        w,h=cam['resolution']
        to_pixels=np.array([[w/2,0,0,w/2],[0,-h/2,0,h/2],[0,0,0,1]])
        matrices.append(to_pixels @ cam['projection'] @ np.array(cam['world_to_camera']))
    a,b=matrices
    _,_,vh=np.linalg.svd(a)
    x,y,z=b@vh[-1]
    cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return cross @ b @ np.linalg.pinv(a)


def candidates(image,point,bank,prior):
    scores,x,y=patch_scores(image,point,bank,prior)
    points,values=[],[]
    for _ in range(8):
        r,c=np.unravel_index(scores.argmax(),scores.shape)
        points.append((x+c,y+r,1))
        values.append(scores[r,c])
        scores[max(0,r-3):r+4,max(0,c-3):c+4]=-np.inf
    return np.array(points),np.array(values)


def pair_scores(front,oblique,matrix):
    a,sa=front
    b,sb=oblique
    lines_b=a@matrix.T
    lines_a=b@matrix
    residual=lines_b@b.T
    distance=np.abs(residual)/np.sqrt((lines_b[:,:2]**2).sum(1)[:,None]+(lines_a[:,:2]**2).sum(1))
    score=sa[:,None]+sb[None,:]-.04*distance
    return score,distance


def select_pair(front,oblique,matrix):
    a,b=front[0],oblique[0]
    score,_=pair_scores(front,oblique,matrix)
    i,j=np.unravel_index(score.argmax(),score.shape)
    return a[i,:2],b[j,:2]


def prepare_wave(trial, rendered=False):
    output=trial/'blender-views/size-test'
    panels={v:[] for v in views}
    indices=[]
    if rendered:
        for view in views:
            paths=sorted((output/view).glob('frame-*.png'))
            frame_ids=[int(p.stem.split('-')[-1])-1 for p in paths]
            if indices and indices!=frame_ids:
                raise ValueError('Rendered cameras have different frame indices')
            indices=frame_ids
            panels[view]=[Image.open(p).convert('RGB') for p in paths]
        with np.load(trial/'motion.npz') as motion:
            np.testing.assert_array_equal(indices,np.arange(0,len(motion['time_s']),10))
    else:
        for t,image in enumerate(video_frames(trial)):
            if t%10:
                continue
            indices.append(t)
            for i,view in enumerate(views):
                directory=output/view
                directory.mkdir(parents=True,exist_ok=True)
                tile=image[:,i*320:(i+1)*320]
                if not cv2.imwrite(str(directory/f'frame-{t+1:04}.png'),tile):
                    raise OSError(directory)
                panels[view].append(Image.fromarray(cv2.cvtColor(tile,cv2.COLOR_BGR2RGB)))
    predictions={}
    with np.load(folder/'arm-size-weights.npz') as model:
        for i,view in enumerate(views):
            images=panels[view]
            h,origin=frame_geometry(images[0])
            ref_h,ref_origin=frame_geometry(first_training_frame(i))
            scale=ref_h/h
            shift=ref_origin-origin*scale
            affine=(1/scale,0,-shift[0]/scale,0,1/scale,-shift[1]/scale)
            batch=[np.asarray(im.transform(im.size,Image.Transform.AFFINE,affine,Image.Resampling.BILINEAR)
                   .resize((40,40),Image.Resampling.BOX)).ravel() for im in images]
            raw=(np.asarray(batch)/255-model['mean'])@model['coef']+model['intercept']
            predictions[view+'_pixels']=(raw.reshape(-1,3,2)-shift)/scale
    path=output/'arm-size-predictions.npz'
    np.savez_compressed(path,frame_indices=indices,**predictions)
    return path


def main():
    cv2.setNumThreads(2)
    trials = []
    for source in sources:
        video, = (standing/'candidates'/source).glob('*/paired.mp4')
        trials.append(video.parent)
    hashes = [source_id(t.parent) for t in trials]
    assert source_id(standing/'raise-right') not in hashes
    radius, prior = 8, .04
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wave',action='store_true')
    parser.add_argument('--sized-wave',action='store_true',help='Use synchronized PNGs from both resized wave trials.')
    args=parser.parse_args()
    wave=args.wave or args.sized_wave
    weights=folder/'arm-reach-templates.npz'
    if wave:
        with np.load(weights) as trained:
            bank=dict(trained)
        trial=standing/'candidates/right-wave-261125451/standing-controller-50hz-d450'
        assert source_id(trial.parent) not in hashes
        if args.sized_wave:
            sizes=sorted(trial.parent.glob('*-body*-scaled-gains'))
            assert len(sizes)==2
            paths=[prepare_wave(size,rendered=True) for size in sizes]
        else:
            paths=[prepare_wave(trial)]
    else:
        bank=templates(trials,radius,joints,stride=4)
        np.savez_compressed(weights,**bank)
        paths=sorted((standing/'raise-right').glob('*-body*-scaled-gains/blender-views/size-test/arm-size-predictions.npz'))
    report = dict(sources=sources, source_hashes=hashes, joint_indices=joints, patch_radius_px=radius,
                  search_radius_px=36, displacement_prior=prior, sampling_stride=4,
                  weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), trials={})
    for path in paths:
        calibration=json.loads((path.parents[1]/'calibration-and-joints.json').read_text())['views']
        result={}
        per_view={}
        peaks={}
        with np.load(path) as baseline:
            frames=baseline['frame_indices']
            for panel,view in enumerate(views):
                original=baseline[view+'_pixels']
                predicted=[]
                peaks[view]=[]
                for frame,points in zip(frames,original):
                    image=cv2.imread(str(path.parent/view/f'frame-{frame+1:04}.png'))
                    options=[candidates(image,p,bank[f'v{panel}_w{j}'],prior) for j,p in enumerate(points)]
                    peaks[view].append(options)
                    predicted.append([pts[0,:2] for pts,_ in options])
                predicted=np.array(predicted)
                truth=np.asarray(calibration[view]['pixels'])[frames][:,joints]
                result[view+'_pixels']=predicted
                per_view[view]={key:np.linalg.norm(points-truth,axis=2).mean(axis=0).tolist()
                                for key,points in [('original_joint_mean_px',original),('refined_joint_mean_px',predicted)]}
        np.savez_compressed(path.with_name('arm-patch-predictions.npz'),frame_indices=frames,**result)
        matrix=fundamental(calibration)
        paired=np.array([[select_pair(f,b,matrix) for f,b in zip(left,right)]
                         for left,right in zip(peaks['front'],peaks['oblique'])])
        np.savez_compressed(path.with_name('arm-paired-patch-predictions.npz'),frame_indices=frames,
                            front_pixels=paired[:,:,0],oblique_pixels=paired[:,:,1])
        # Freeze segment lengths from the first second of this dancer's paired estimates.
        recovered=reconstruct({view:paired[:,:,i] for i,view in enumerate(views)},calibration)
        lengths=np.linalg.norm(np.diff(recovered,axis=1),axis=2)
        reference=np.median(lengths[:5],axis=0)
        resolved=np.all(np.abs(lengths/reference-1)<=.20,axis=1)
        resolved[:5]=False
        checked=paired.astype(float)
        checked[~resolved]=-1  # Outside the image; the browser withholds reconstruction.
        np.savez_compressed(path.with_name('arm-length-checked-predictions.npz'),frame_indices=frames,
                            front_pixels=checked[:,:,0],oblique_pixels=checked[:,:,1],
                            initial_segment_lengths_m=reference,estimated_lengths_m=lengths,accepted=resolved)
        report['trials'][path.parents[2].name]=per_view
    (folder/('arm-patch-sized-wave.json' if args.sized_wave else 'arm-patch-wave.json' if wave else 'arm-patch-training.json')).write_text(json.dumps(report,indent=2)+'\n')


if __name__ == "__main__":
    main()
