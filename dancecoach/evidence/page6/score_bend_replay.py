"""Compare frozen video observations with the simulator after inference."""
import argparse
import json
from pathlib import Path
import numpy as np

folder = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--human-mesh', action='store_true')
parser.add_argument('--plain',action='store_true')
args = parser.parse_args()
human = args.human_mesh or args.plain
stem = 'bend-human' if human else 'bend-video'
if args.plain:
    stem = 'bend-human-plain'
samples = json.loads((folder/f'{stem}-observations.json').read_text())['samples']
site = folder.parents[1]/'site/6'
scores = []
for build in json.loads((site/'bend-depths.json').read_text()):
    for view, truth in build['views'].items():
        rows = [r for r in samples if r['build']==build['segment'] and r['view']==view]
        for method in (('pose',) if human else ('pose','dots')):
            measured = [(r['video_s'],np.array(r[method])) for r in rows if r[method] is not None]
            baseline = [p for t,p in measured if .5 <= t+.02 <= 1.]
            score = dict(build=build['segment'],view=view,method=method,frames=len(rows),valid=len(measured))
            if baseline:
                ref = np.array(baseline)
                y0 = ref[:,0,:,1].mean()
                scale = np.linalg.norm(ref[:,0]-ref[:,1],axis=2).mean()
                peak, t_peak = max(((p[0,:,1].mean()-y0)/scale,t) for t,p in measured)
                score.update(peak=float(peak),video_peak_s=t_peak,
                             projected_error=float(peak-truth['peak_drop_projected_thigh_lengths']),
                             world_error=float(peak-build['peak_drop_thigh_lengths']))
            scores.append(score)
(site/f'{stem}-scores.json').write_text(json.dumps(scores,indent=2)+'\n')
for s in scores:
    print(s['build'],s['view'],s['method'],s['valid'],round(s['peak'],4) if 'peak' in s else None)
