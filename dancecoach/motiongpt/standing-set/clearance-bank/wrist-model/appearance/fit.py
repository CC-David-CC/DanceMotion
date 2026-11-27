"""Fit a wrist refinement from a local RGB patch and frozen arm landmarks."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from correct import bank, basis, read, reserved


def features(image, pose, side, shift):
    axes = basis(pose, side)
    if axes is None:
        return None
    center = np.array(pose[side+'_wrist']) + shift
    radius = int(np.clip(np.linalg.norm(axes[:,0])*.55, 12, 32))
    x,y = np.round(center).astype(int)
    patch = image.crop((x-radius,y-radius,x+radius,y+radius)).resize((8,8), Image.Resampling.BILINEAR)
    pixels = np.asarray(patch, dtype=float)/255.
    return np.r_[1., pixels.ravel(), axes.ravel()/radius], radius


def frames(folder):
    predictions = read(folder/'vitpose-predictions.json')
    for key, frame in read(folder/'images.json').items():
        people = predictions['rows'][key]
        if len(people)==1:
            capture = folder/frame['clip']/'capture'
            tick, view = frame['tick'], frame['view']
            with Image.open(capture/view/f'{tick:04d}.png') as im:
                yield people[0], im.convert('RGB'), capture, view, tick, frame['clip']
    return


splits = read(here.parent/'fit.json')['splits']
samples = {'train':[], 'validation':[]}
for pose, image, capture, view, tick, clip in frames(bank):
    split = splits.get(clip)
    if split not in samples:
        continue
    target = np.load(capture/(view+'-targets.npy'))[tick,0]
    shifts = [(0,0),(5,0),(-5,0),(0,5),(0,-5)] if split=='train' else [(0,0)]
    for i, side in enumerate(('left','right')):
        for shift in shifts:
            feature = features(image, pose, side, shift)
            if feature is None:
                continue
            x, radius = feature
            delta = target[20+i]-pose[side+'_wrist']-shift
            samples[split].append((x, delta/radius, radius))

x, y, _ = map(np.array, zip(*samples['train']))
v, t, radius = map(np.array, zip(*samples['validation']))
lambdas = [1,10,100]
weights = [np.linalg.solve(x.T@x + strength*np.eye(x.shape[1]), x.T@y) for strength in lambdas]
errors = [float(np.median(np.linalg.norm(v@w-t,axis=1)*radius)) for w in weights]
selected = int(np.argmin(errors))
w = weights[selected]
np.savez(here/'weights.npz', weights=w, development_hashes=np.load(here.parent/'weights.npz')['development_hashes'])
print(dict(validation_errors_px=errors, strength=lambdas[selected]))
for name, folder in [('original',reserved/'original-rig'),('rotated',reserved)]:
    predictions = read(folder/'vitpose-predictions.json')
    keys = {(r['clip'],r['view'],r['tick']):k for k,r in read(folder/'images.json').items()}
    for pose, image, capture, view, tick, clip in frames(folder):
        output = predictions['rows'][keys[clip,view,tick]][0]
        for side in ('left','right'):
            f = features(image, pose, side, (0,0))
            if f is not None:
                feature, radius = f
                key = side+'_wrist'
                output[key] = (pose[key]+radius*(feature@w)).tolist()
    (here/(name+'.json')).write_text(json.dumps(predictions)+'\n')
