"""Compare frozen per-view predictions on wave 420 with Blender wrist projections."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
folder = root / 'dataset/wave-420-dropouts'
trial = root / 'motiongpt/standing-set/candidates/right-wave-261125420/standing-controller-50hz-d450'
cal = json.loads((trial / 'blender-views/calibration-and-joints.json').read_text())
tracks = json.loads((folder / 'dropout-wrist-tracks.json').read_text())['tracks']
report = {}
arrays = {}
flow = np.load(folder / 'clean-flow-pixels.npz')
with np.load(root / 'evidence/page10/wave-kernel-four-predictions.npz') as learned:
    for view in ('front', 'oblique'):
        rows = tracks[view + '_0']
        assert [r['frame'] for r in rows] == list(range(len(rows)))
        truth = np.array(cal['views'][view]['pixels'])[:, 21]
        for method, prediction in [('patch', np.array([r['xy'] for r in rows])),
                                   ('flow', flow[view]),
                                   ('learned', learned[f'420_{view}_pixels'][:, 2])]:
            error = np.linalg.norm(prediction - truth[:len(prediction)], axis=1)
            name = f'{method}_{view}'
            arrays[name + '_error_px'] = error
            bad = np.flatnonzero(error[1:] > 5) + 1
            frame = int(bad[0]) if len(bad) else None
            report[name] = dict(first_frame_over_5px=frame,
                                seconds=float(cal['time_s'][frame]) if frame is not None else None,
                                within_5px=int((error[1:] <= 5).sum()), scored_frames=len(truth)-1, tracked_frames=len(error)-1,
                                median_px=float(np.median(error[1:])))
            if frame is not None and method == 'patch':
                report[name]['correlation_at_first_miss'] = rows[frame]['correlation']
np.savez_compressed(folder / 'clean-view-errors.npz', **arrays)
(folder / 'clean-view-errors.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
