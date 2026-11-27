"""Select a stereo wrist reporting threshold on wave 420 and transfer it unchanged."""
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'observer/single_view'))
from triangulate import reconstruct


def folder(wave):
    return root/f'dataset/wave-{wave}-dropouts'


def measurements(wave):
    native = json.loads((folder(wave)/'vitpose-full-frame-native.json').read_text())
    trial = root/f'motiongpt/standing-set/candidates/right-wave-261125{wave}/standing-controller-50hz-d450'
    calibration = json.loads((trial/'blender-views/calibration-and-joints.json').read_text())['views']
    points, scores, matrices = {}, {}, {}
    for view in ('front', 'oblique'):
        rows = [r for r in native['rows'] if r['view'] == view]
        assert [r['tick'] for r in rows] == list(range(len(rows)))
        points[view] = np.array([r['poses'][0]['points'][10] for r in rows])
        scores[view] = np.array([r['poses'][0]['scores'][10] for r in rows])
        cam = calibration[view]
        matrices[view] = np.array(cam['projection']) @ cam['world_to_camera']
    xyz = reconstruct(points, calibration)
    residuals = []
    for view, matrix in matrices.items():
        clip = xyz @ matrix[:, :3].T + matrix[:, 3]
        uv = (1 + clip[:, :2]/clip[:, 3:4]*[1,-1])*np.array(calibration[view]['resolution'])/2
        residuals.append(np.where(clip[:,3]>0, np.linalg.norm(uv-points[view],axis=1), np.inf))
    return np.minimum(scores['front'], scores['oblique'])[1:], np.maximum(*residuals)[1:]


def accuracy(wave, length):
    good = np.zeros(length, dtype=bool)
    with np.load(folder(wave)/'vitpose-full-frame-stereo.npz') as saved:
        good[saved['frames']-1] = saved['error_cm'] <= 5
    return good


def counts(accepted, good):
    correct = int(np.count_nonzero(accepted & good))
    wrong = int(np.count_nonzero(accepted & ~good))
    return dict(correct=correct, wrong=wrong, withheld=int((~accepted).sum()),
                precision=correct/(correct+wrong) if correct+wrong else None)


confidence, residual = measurements(420)
good = accuracy(420, len(confidence))
baseline = (confidence >= .2) & (residual <= 3)
available_good = (baseline & good).sum()
candidates = []
for threshold in np.arange(2,10)/10:
    for pixels in (.5, 1., 1.5, 2., 2.5, 3.):
        accepted = (confidence >= threshold) & (residual <= pixels)
        result = counts(accepted, good)
        # F0.5 weights precision four times as heavily as recall.
        f05 = 1.25*result['correct']/(accepted.sum()+.25*available_good)
        candidates.append((f05, result['correct'], float(threshold), pixels))
_, _, threshold, pixels = max(candidates)
rule = dict(fitted_on=420, minimum_confidence=threshold, maximum_reprojection_px=pixels,
            objective='F0.5 relative to baseline-correct frames on wave 420')
(folder(420)/'wrist-reporting-rule.json').write_text(json.dumps(rule,indent=2)+'\n')
for wave in (420,451,453):
    confidence, residual = measurements(wave)
    baseline = (confidence >= .2) & (residual <= 3)
    accepted = (confidence >= threshold) & (residual <= pixels)
    np.savez_compressed(folder(wave)/'wrist-reporting-decisions.npz',
                        confidence=confidence,residual_px=residual,baseline=baseline,accepted=accepted,
                        frame=np.arange(1,len(accepted)+1))
    good = accuracy(wave,len(accepted))
    with np.load(folder(wave)/'vitpose-full-frame-stereo.npz') as original:
        np.testing.assert_array_equal(np.flatnonzero(baseline)+1,original['frames'][original['accepted']])
    result = dict(rule=rule, baseline=counts(baseline,good), selected=counts(accepted,good))
    (folder(wave)/'wrist-reporting-results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(wave,result)
