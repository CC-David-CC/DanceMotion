"""Keep shoulder-relative generated arm motion over the wave's first standing pose."""
import hashlib
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from score_proportioned_basics import builds, root, trial
from score_shoe_drift import measure as measure_shoes
from run_standing_suite import measure, wave_counts
from body_size import baseline_equivalent_pose


def check(pose):
    axis = pose[0, 2] - pose[0, 1]
    axis[1] = 0
    axis /= np.linalg.norm(axis)
    toes = pose[:, 10:12, :][:, :, [0, 2]]
    return dict(toe_peak_mm=(1000*np.linalg.norm(toes-toes[:1], axis=2).max(axis=0)).tolist(),
                left_excursions=wave_counts((pose[:,20]-pose[:,16]) @ axis, pose[:,20,1] > pose[:,18,1]),
                right_excursions=measure('right-wave', pose)['half_excursions'])


source = root/'right-wave/motion.npz'
with np.load(source) as archive:
    original = archive['positions_y_up']
pose = np.repeat(original[:1], len(original), axis=0)
# Translate both moving right-arm endpoints equally to preserve the original segment vectors.
pose[:, [19, 21]] = pose[:, 17:18] + (original[:, [19, 21]] - original[:, 17:18])
# Optional time stretch interpolates joint positions and keeps the original 20 Hz sample rate.
stretch = 3 if '--third-speed' in sys.argv else 2 if '--half-speed' in sys.argv else 1
if stretch > 1:
    frames = np.arange((len(pose)-1)*stretch+1)/stretch
    lo = frames.astype(int)
    weight = (frames-lo)[:, None, None]
    pose = ((1-weight)*pose[lo] + weight*pose[np.minimum(lo+1, len(pose)-1)]).astype(pose.dtype)
hold = '--hold-first' in sys.argv
if hold:
    if stretch != 2:
        raise ValueError('The hold control uses the half-speed target.')
    hold_tick = 22
    extra_ticks = 12
    pose = np.concatenate((pose[:hold_tick+1], np.repeat(pose[hold_tick:hold_tick+1], extra_ticks, axis=0),
                           pose[hold_tick+1:]))
target = check(pose)
assert max(target['toe_peak_mm']) == 0 and target['right_excursions'] == [4] and not any(target['left_excursions'])
folder = here/{1:'composed', 2:'composed-half-speed', 3:'composed-third-speed'}[stretch]
if hold:
    folder = here/'composed-held-first'
folder.mkdir(exist_ok=True)
file = folder/'motion.npz'
if file.exists():
    with np.load(file) as archive:
        np.testing.assert_array_equal(archive['positions_y_up'], pose)
else:
    np.savez(file, positions_y_up=pose)


def simulate(build):
    row = trial(('right-wave', folder, build, 675, '', 1., 0., False))
    with np.load(root/row['trial']/'motion.npz') as archive:
        xyz = archive['positions_y_up']
    row['realized'] = check(xyz)
    normalized = check(baseline_equivalent_pose(xyz, *builds[build][:2]))
    row['normalized_excursions'] = {key: normalized[key] for key in ('left_excursions','right_excursions')}
    row['shoe_landmarks'] = measure_shoes(row)['landmarks']
    row['planted_pass'] = bool(row['passed'] and not any(normalized['left_excursions'])
                               and max(row['realized']['toe_peak_mm']) <= 10)
    return row


with ThreadPoolExecutor(max_workers=2) as pool:
    rows = list(pool.map(simulate, builds))
result = dict(source=str(source.relative_to(root)), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              method=__doc__, playback_rate=1/stretch, target=target, toe_limit_mm=10, trials=rows)
if hold:
    result['target_hold'] = dict(start_s=hold_tick/20, extra_s=extra_ticks/20, sample_hz=20)
(folder/'results.json').write_text(json.dumps(result, indent=2)+'\n')
for row in rows:
    print(row['build'], row['realized'], row['planted_pass'])
