"""Fit or apply a shared wrist patch regressor around ViTPose's right wrist."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'observer/single_view'))
from triangulate import reconstruct

views = ('front', 'oblique')
folder = root/'dataset/wrist-patch-refiner'
folder.mkdir(exist_ok=True)
weights = folder/'model.npz'


def trial(wave):
    return root/f'motiongpt/standing-set/candidates/right-wave-261125{wave}/standing-controller-50hz-d450'


def observations(wave):
    movie = root/(f'evidence/page10/wave-{wave}-50hz.mp4' if wave != 420 else 'site/10/wave-420-two-views-50hz.mp4')
    source = root/f'dataset/wave-{wave}-dropouts/vitpose-full-frame-observations.json'
    obs = json.loads(source.read_text())
    assert hashlib.sha256(movie.read_bytes()).hexdigest() == obs['movie_sha256']
    video = cv2.VideoCapture(str(movie))
    for index,row in enumerate(obs['rows']):
        frame, camera = divmod(index, 2)
        if not camera:
            ok, image = video.read()
            assert ok
        assert (row['frame'],row['view']) == (frame,views[camera])
        ok, jpeg = cv2.imencode('.jpg', image[camera*320:(camera+1)*320], [cv2.IMWRITE_JPEG_QUALITY,90])
        assert ok and hashlib.sha256(jpeg).hexdigest() == row['jpeg_sha256']
        if row['wrist_px'] is not None:
            yield frame, camera, cv2.imdecode(jpeg,cv2.IMREAD_COLOR), np.array(row['wrist_px'])
    assert not video.read()[0]
    video.release()


def patch(image, point):
    crop = cv2.getRectSubPix(image,(41,41),tuple(point.astype(np.float32)))
    return cv2.resize(crop,(12,12),interpolation=cv2.INTER_AREA).ravel().astype(np.float32)/255


def distances(x,y):
    return np.maximum(0,(x*x).sum(1)[:,None]+(y*y).sum(1)-2*x@y.T)


def wave_examples():
    for wave in (420,451):
        cameras = json.loads((trial(wave)/'blender-views/calibration-and-joints.json').read_text())['views']
        for frame,camera,image,point in observations(wave):
            if frame % 4:
                continue
            true_point = np.array(cameras[views[camera]]['pixels'][frame][21])
            yield image, point, true_point


def raise_examples(bank, sources, both_wrists):
    poses = {r['case']:r['poses'] for r in json.loads((bank/'vitpose-native.json').read_text())['rows']}
    for key, sample in json.loads((bank/'images.json').read_text()).items():
        capture = bank/sample['clip']/'capture'
        source = json.loads((capture/'scene.json').read_text())['source']
        if source['split'] != 'train' or len(poses[key]) != 1:
            continue
        person, = poses[key]
        sources.add(source['native_positions_sha256'])
        view,tick = sample['view'],sample['tick']
        joints = np.load(capture/(view+'-targets.npy'))[tick,0]
        image = cv2.imread(str(capture/view/f'{tick:04}.png'))
        for detector_joint,reference_joint in ([(10,21),(9,20)] if both_wrists else [(10,21)]):
            if person['scores'][detector_joint] < .2:
                continue
            for scale in (.6,.75,.9):
                resized = cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                mark = (np.array(person['points'][detector_joint])+.5)*scale-.5
                target = (joints[reference_joint]+.5)*scale-.5
                if detector_joint==9:
                    resized=cv2.flip(resized,1)
                    mark[0]=resized.shape[1]-1-mark[0]
                    target[0]=resized.shape[1]-1-target[0]
                yield resized,mark,target


def fit(mixed=False,both_wrists=False):
    from itertools import chain
    inputs, targets = [], []
    sources = set()
    examples = wave_examples()
    if mixed:
        examples = chain(examples,raise_examples(root/'motiongpt/standing-set/clearance-bank',sources,both_wrists))
    for image, point, true_point in examples:
        for shift in ((0,0),(4,0),(-4,0),(0,4),(0,-4)):
            center = point + shift
            offset = true_point-center
            if np.linalg.norm(offset)<=20:
                inputs.append(patch(image,center))
                targets.append(offset)
    inputs=np.stack(inputs)
    d=distances(inputs,inputs)
    bandwidth=float(np.median(d[d>0]))
    kernel=np.exp(-d/bandwidth)
    kernel.flat[::len(kernel)+1]+=.03
    alpha=np.linalg.solve(kernel,np.stack(targets))
    np.savez_compressed(weights,support=inputs,alpha=alpha,bandwidth=bandwidth,train_waves=[420,451],raise_sources=sorted(sources))


def evaluate(wave):
    with np.load(weights) as model:
        assert wave not in model['train_waves']
        rows=list((frame,camera,point,patch(image,point)) for frame,camera,image,point in observations(wave))
        offsets=np.exp(-distances(np.stack([r[3] for r in rows]),model['support'])/model['bandwidth']) @ model['alpha']
    n=len(json.loads((root/f'dataset/wave-{wave}-dropouts/vitpose-full-frame-observations.json').read_text())['rows'])//2
    pixels=np.full((n,2,2),np.nan)
    for (frame,camera,point,_),offset in zip(rows,offsets,strict=True):
        pixels[frame,camera]=point+offset
    np.savez_compressed(folder/f'wave-{wave}-pixels.npz',pixels=pixels,weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    cameras=json.loads((trial(wave)/'blender-views/calibration-and-joints.json').read_text())['views']
    frames=np.flatnonzero(np.isfinite(pixels).all(axis=(1,2)) & (np.arange(n)>0))
    xyz=reconstruct({v:pixels[frames,c] for c,v in enumerate(views)},cameras)
    accepted=np.ones(len(frames),bool)
    for c,v in enumerate(views):
        matrix=np.asarray(cameras[v]['projection']) @ cameras[v]['world_to_camera']
        clip=xyz@matrix[:,:3].T+matrix[:,3]
        uv=(1+clip[:,:2]/clip[:,3:4]*[1,-1])*np.asarray(cameras[v]['resolution'])/2
        accepted &= (clip[:,3]>0)&(np.linalg.norm(uv-pixels[frames,c],axis=1)<=3)
    with np.load(trial(wave)/'motion.npz') as motion:
        truth=motion['positions_y_up'][frames,21][:,[0,2,1]]*[1,-1,1]
    error=100*np.linalg.norm(xyz-truth,axis=1)
    np.savez_compressed(folder/f'wave-{wave}-stereo.npz',frames=frames,xyz_m=xyz,accepted=accepted,error_cm=error)
    result=dict(scored=n-1,accurate=int((accepted&(error<=5)).sum()),inaccurate=int((accepted&(error>5)).sum()),withheld=n-1-int(accepted.sum()))
    (folder/f'wave-{wave}-results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(wave,result)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit',action='store_true')
    parser.add_argument('--evaluate',type=int,nargs='*',default=[])
    parser.add_argument('--mixed',action='store_true')
    parser.add_argument('--both-wrists',action='store_true',help='Include mirrored left wrist examples from training raises.')
    args=parser.parse_args()
    if args.both_wrists and not args.mixed:
        parser.error('--both-wrists requires --mixed')
    if args.mixed:
        folder=folder/('mixed-mirrored' if args.both_wrists else 'mixed')
        folder.mkdir(exist_ok=True)
        weights=folder/'model.npz'
    if args.fit:
        fit(args.mixed,args.both_wrists)
    for wave in args.evaluate:
        evaluate(wave)
