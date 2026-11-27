"""Count sustained rises from anonymous ankle detections and calibrated camera matrices at 5 Hz."""
import argparse
import json
from pathlib import Path
import numpy as np


def estimate_height(measurements):
    matrices = []
    origins = []
    for uv, intrinsics, extrinsics in measurements:
        rotation, translation = extrinsics[:,:3], extrinsics[:,3]
        ray = rotation.T @ np.linalg.solve(intrinsics, [*uv, 1])
        ray /= np.linalg.norm(ray)
        matrices.append(np.eye(3)-np.outer(ray,ray))
        origins.append(-rotation.T @ translation)
    if len(matrices)<2 or np.linalg.cond(np.sum(matrices,axis=0))>1e8:
        return None
    point = np.linalg.solve(np.sum(matrices,axis=0),sum(m@o for m,o in zip(matrices,origins)))
    return float(point[2])


def count(records, calibration):
    observations = {}
    for r in records:
        tick, stream = r['frame'], r['stream']
        if tick%10 or stream in observations.setdefault(tick,{}):
            raise ValueError('Expected unique observations on the 5 Hz grid')
        observations[tick][stream] = r['ankles'][0]
    heights = {}
    for tick, views in sorted(observations.items()):
        rays = []
        for stream,uv in views.items():
            if uv is not None:
                camera = calibration[stream][str(tick)]
                rays.append((uv,np.array(camera['K']),np.array(camera['cv'])))
        height = estimate_height(rays)
        if height is not None:
            heights[tick] = height
    standing = [v for t,v in heights.items() if t in (0,10)]
    if not standing:
        return dict(count=None,reason='Missing standing baseline',heights_m=heights)
    baseline = float(np.median(standing))
    runs = []
    for t,v in heights.items():
        if v-baseline>=.035:
            if runs and runs[-1][-1]==t-10:
                runs[-1].append(t)
            else:
                runs.append([t])
    spans = [(r[0],r[-1]) for r in runs if len(r)>=3]
    near = {t for t,v in heights.items() if abs(v-baseline)<=.015}
    resets = [any({t,t+10,t+20}<=near for t in range(end+10,start-20+1,10))
              for (_,end),(start,_) in zip(spans,spans[1:])]
    return dict(count=int(bool(spans))+sum(resets),raw_intervals_s=[[a/50,b/50] for a,b in spans],
                intervening_returns=resets,baseline_m=baseline,heights_m=heights)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('predictions','calibration','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    result=count(json.loads(args.predictions.read_text())['records'],json.loads(args.calibration.read_text()))
    args.output.write_text(json.dumps(result,indent=2)+'\n')
