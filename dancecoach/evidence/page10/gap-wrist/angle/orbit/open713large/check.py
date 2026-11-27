"""Prepare blind inputs, freeze bilateral stereo estimates, then score the reported wrists."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[5]
heatmaps = here.parent / 'wrist-heatmap'
sys.path.insert(0, str(heatmaps))
sys.path.insert(0, str(root / 'motiongpt/ensemble-pilot'))
from prepare import gray, source_id
from pair_views import intersect

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('action',choices=['prepare','observe','score'])
parser.add_argument('--capture',type=Path,default=here)
parser.add_argument('--output',type=Path,default=here)
parser.add_argument('--conditions',nargs='+',default=['blue','green','black'])
parser.add_argument('--weights',type=Path,nargs=2,default=[heatmaps/'mixed/arm-heatmaps.pt',heatmaps/'mixed/mirrored/arm-heatmaps.pt'])
args=parser.parse_args()
capture=args.capture
output=args.output
output.mkdir(parents=True,exist_ok=True)
camera = json.loads((capture / 'cameras.json').read_text())
trial = root / camera['trial']
conditions = args.conditions
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare():
    src = source_id(trial.parent)
    for name in ['training.json', 'mixed/training.json']:
        training = json.loads((heatmaps / name).read_text())['sources']
        assert src not in {s['motion'] for s in training}
    for condition in conditions:
        images = np.stack([np.stack([gray(p) for p in sorted((capture/condition/'rgb'/v).glob('*.png'))])
                           for v in ('front', 'oblique')])
        assert images.shape == (2, len(camera['time_s']), 160, 160)
        np.savez_compressed(output/f'input-{condition}.npz', x=images)

def observe():
    matrices = []
    for v in ('front','oblique'):
        c = camera['views'][v]
        m = np.array(c['projection']) @ np.array(c['world_to_camera'])
        matrices.append(np.stack([(m[...,0,:]+m[...,3,:])*160,
                                  (m[...,3,:]-m[...,1,:])*160,m[...,3,:]],axis=-2))
    for condition in conditions:
        preds = [np.load(output/name/f'pred-{condition}.npz')['xy'][:,:,4:6] for name in ('mixed','mirrored')]
        agreement = np.linalg.norm(preds[0]-preds[1], axis=-1).max(axis=0)
        pixels = np.mean(preds, axis=0)
        world = np.full((*agreement.shape,3), np.nan)
        for tick, side in zip(*np.where(agreement<=4)):
            xyz = intersect([matrices[0],matrices[1][tick]],pixels[:,tick,side])
            if xyz is not None:
                world[tick,side] = xyz
        np.savez_compressed(output/f'frozen-{condition}.npz',world_m=world,disagreement_px=agreement)

def score():
    assert digest(trial/'motion.npz') == camera['motion_sha256']
    truth = np.load(trial/'motion.npz')['positions_y_up'][:,20:22][:,:,[0,2,1]]*[1,-1,1]
    results = {}
    for condition in conditions:
        path = output/f'frozen-{condition}.npz'
        world = np.load(path)['world_m']
        err = 100*np.linalg.norm(world-truth,axis=-1)
        by_side = {}
        for name, errors in zip(('left','right','both'),(err[:,0],err[:,1],err.max(axis=1))):
            accepted = errors[np.isfinite(errors)]
            good = int(sum(accepted<=10))
            by_side[name] = dict(ticks=len(err),reported=len(accepted),within_10cm=good,
                                 passed=bool(len(accepted)>=.25*len(err) and good>=.9*len(accepted)))
        results[condition] = dict(frozen_sha256=digest(path),scores=by_side)
    report = dict(source=source_id(trial.parent), motion=camera['motion_sha256'], results=results,
                  weights={str(p.resolve().relative_to(heatmaps)):digest(p) for p in args.weights})
    (output/'scores.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(results))

{'prepare':prepare,'observe':observe,'score':score}[args.action]()
