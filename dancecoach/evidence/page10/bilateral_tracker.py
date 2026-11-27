"""Train and evaluate bilateral forearm sweep recovery on paired simulated video."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from infer_wave_tracker import arm_relative_events, features, predict, reconstruct, views
from train_wave_tracker import fit, here, root, source_id, trial, video

folder = here / 'bilateral'
ids = [16,18,20,17,19,21]
base = root / 'motiongpt/standing-set/candidates'
camera_path = trial(420) / 'blender-views/calibration-and-joints.json'


def cameras(path):
    source = json.loads(path.read_text())['views']
    return {v: {key: source[v][key] for key in ('resolution','projection','world_to_camera')} for v in views}


def truth(path):
    with np.load(path / 'motion.npz') as motion:
        return motion['positions_y_up'][:,ids][:,:,[0,2,1]] * [1,-1,1]


def project(xyz, camera):
    mat = np.asarray(camera['projection']) @ camera['world_to_camera']
    clip = xyz @ mat[:, :3].T + mat[:, 3]
    return (1 + clip[:, :, :2] / clip[:, :, 3:] * [1,-1]) * np.asarray(camera['resolution']) / 2


def events(xyz, pixels):
    result = {}
    for side, part in [('left',slice(0,3)), ('right',slice(3,6))]:
        rec = arm_relative_events(xyz[:,part], {v:p[:,part] for v,p in pixels.items()}, relative_to_elbow=True)
        rec['criterion'] = f'{side.capitalize()} wrist above its shoulder in both views and 3D; lateral forearm sweeps along room X.'
        rec['lateral_origin'] = side + ' elbow'
        result[side] = rec
    return result


def fit_arm_regions(x, y):
    """Emphasize each arm's training region independently in each normalized camera."""
    yy, xx = np.mgrid[:64,:64]
    grid = (np.stack((xx,yy),axis=-1).reshape(-1,2)+0.5)*5
    models = {}
    for side,part in [('left',slice(0,3)),('right',slice(3,6))]:
        # Include shoulder, elbow and wrist throughout the source performances.
        pts = y[:,:,part].transpose(1,0,2,3).reshape(2,-1,2)
        center = pts.mean(axis=1)
        radius = np.maximum(2 * pts.std(axis=1), 32.)
        delta = (grid[None,:,:]-center[:,None,:])/radius[:,None,:]
        weights = (0.1 + 0.9*np.exp(-0.5*(delta**2).sum(axis=2))).astype(np.float32)
        model = fit(x * weights, y[:,:,part])
        models.update({side+'_'+k: v for k,v in model.items()})
        models[side+'_region'] = weights
    return models


def predict_bilateral(x, model):
    if 'left_region' not in model:
        return predict(x,model)
    arms = []
    for side in ('left','right'):
        arm = {k.removeprefix(side+'_'):model[k] for k in model if k.startswith(side+'_')}
        arms.append(predict(x * arm['region'],arm))
    return {v: np.concatenate([a[v] for a in arms],axis=1) for v in views}


def observe(clip, cal, weights, output):
    with np.load(weights) as model:
        if 'canonical_framing' in model and model['canonical_framing'].item():
            from normalize_lab_video import normalized_features
            x, transforms = normalized_features(clip)
            pixels = predict_bilateral(x, model)
            for v,(scale,offset,_) in zip(views, transforms):
                pixels[v] = (pixels[v]-offset)/scale
        else:
            pixels = predict_bilateral(features(clip), model)
    xyz = reconstruct(pixels, cameras(cal))
    np.savez_compressed(output, xyz=xyz, joint_indices=ids, **pixels)
    return events(xyz, pixels)


def benchmark(normalize=False, mixed_builds=False, arm_regions=False):
    destination = folder/'normalized' if normalize else folder
    if mixed_builds:
        destination = destination/'mixed-builds'

    if arm_regions:
        destination = destination/'arm-regions'
    destination.mkdir(parents=True,exist_ok=True)
    training = [(video(s), trial(s), trial(s)/'blender-views/calibration-and-joints.json',
                 10 if s=='raise' else 1, 35 if s=='raise' else 59) for s in (481,482,483,453,'raise')]
    opening = base / 'open-arms-261125411/standing-controller-50hz-d450'
    openings = [opening]
    if mixed_builds:
        extra = sorted(opening.parent.glob('standing-controller-50hz-d450-arm-gravity-body*-scaled-gains'))
        if len(extra) != 2:
            raise ValueError("Expected two resized training builds")
        openings.extend(extra)
    for index, path in enumerate(openings):
        count = 59 // len(openings) + int(index < 59 % len(openings))
        training.append((folder/(path.name+'.mp4'), path, camera_path, 1, count))
    hashes, xs, ys = {}, [], []
    for clip, path, cal, stride, count in training:
        hashes[str(path.relative_to(root))] = source_id(path.parent)
        transforms = None
        if normalize:
            from normalize_lab_video import normalized_features
            x, transforms = normalized_features(clip)
        else:
            x = features(clip)
        labels = truth(path)[::stride]
        assert len(x) == len(labels)
        ticks = np.linspace(0,len(x)-1,count).round().astype(int)
        xs.append(x[ticks])
        projected = [project(labels[ticks], c) for c in cameras(cal).values()]
        if transforms:
            projected = [p * scale + offset for p,(scale,offset,_) in zip(projected,transforms)]
        ys.append(np.stack(projected,axis=1))
    weights = destination/'bilateral-weights.npz'
    fit_model = fit_arm_regions if arm_regions else fit
    model = fit_model(np.concatenate(xs), np.concatenate(ys))
    if normalize:
        model["canonical_framing"] = True
    np.savez_compressed(weights, **model)
    tests = [(f'wave-{s}',video(s),trial(s),trial(s)/'blender-views/calibration-and-joints.json') for s in (420,451)]
    for path in sorted((base/'open-arms-261125650').glob('standing-controller-50hz-d675-arm-gravity-body*-quadratic-lean')):
        tests.append(('open-'+str(len(tests)),folder/(path.name+'.mp4'),path,camera_path))
    controls = json.loads((here/'wave-negative-controls-with-raise.json').read_text())
    for name in ('stand','raise','bend'):
        tests.append((name,here/f'control-{name}-50hz.mp4',base/controls[name]['trial'],camera_path))
    report = dict(training=hashes, training_frames=sum(map(len,xs)), weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), trials={})
    for name,clip,path,cal in tests:
        digest = source_id(path.parent)
        assert digest not in hashes.values()
        output = destination/(name+'-predictions.npz')
        recovered = observe(clip,cal,weights,output)
        ref = truth(path)
        target = events(ref, {v:project(ref,c) for v,c in cameras(cal).items()})
        with np.load(output) as prediction:
            errors = np.linalg.norm(prediction['xyz'][:,[2,5]] - ref[:,[2,5]], axis=2)
        report['trials'][name] = dict(trial=str(path.relative_to(root)),source_sha256=digest,
            media=str(clip.relative_to(root)),camera=str(cal.relative_to(root)),prediction=output.name,
            reference=target,recovered=recovered,mean_wrist_error_cm_left_right=(100*errors.mean(0)).tolist())
        print(name,[(target[s]['complete_cycles'],recovered[s]['complete_cycles']) for s in ('left','right')])
    (destination/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    bench = commands.add_parser('benchmark')
    bench.add_argument('--normalize',action='store_true')
    bench.add_argument('--mixed-builds',action='store_true')
    bench.add_argument('--arm-regions',action='store_true')
    infer = commands.add_parser('observe')
    for arg in ('clip','calibration','output'):
        infer.add_argument(arg,type=Path)
    infer.add_argument('--weights',type=Path,default=folder/'bilateral-weights.npz')
    args = parser.parse_args()
    if args.command == 'benchmark':
        benchmark(args.normalize,args.mixed_builds,args.arm_regions)
    else:
        print(json.dumps(observe(args.clip,args.calibration,args.weights,args.output),indent=2))
