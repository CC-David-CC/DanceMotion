"""Compare load transfer on symmetric planted-foot targets across three uniform builds."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'one-leg-balance'))
from authored_balance import author
from score import digest, longest


def run(case):
    side, scale, legs, folder = case
    output = folder / (('leg-targets' if legs else 'torso') + f'-{scale:g}')
    output.mkdir(exist_ok=True)
    source = output/'motion.npz'
    source.write_bytes((folder/'motion.npz').read_bytes())
    flags = ['--standing-controller', '--standing-target', str(source), '--capture-hz', '50',
             '--arm-gravity', '--track-weight-shift', '--lateral-damping', '450']
    if legs:
        flags.extend(['--lateral', '--hip-pitch'])
    if scale != 1:
        flags.extend(['--body-scale', str(scale), '--size-aware-gains'])
    with (output/'run.log').open('w') as log:
        subprocess.run([sys.executable, str(ROOT.parents[1]/'track_arms.py'), *flags],
                       stdout=log, stderr=log, check=True)
    trial, = output.glob('standing-controller-*/report.json')
    meta = json.loads(trial.read_text())
    assert meta['target_sha256'] == digest(source)
    with np.load(trial.with_name('motion.npz')) as data:
        times = data['time_s']
        loads = data['ground_normal_N_left_right_other']
        realized = data['positions_y_up']
    share = loads[:,side]/np.maximum(loads[:,:2].sum(1), 1e-9)
    support = (loads[:,:2]>0).all(axis=1) & (loads[:,2]==0)
    hold = longest(times, (share>=.65) & support)
    tail = share[times>times[-1]-.5]
    return dict(side=['left','right'][side], scale=scale, source_leg_targets=legs,
                trial=str(trial.parent.relative_to(ROOT)), target_sha256=digest(source),
                hold=hold, final_share=float(tail.mean()), min_final_share=float(tail.min()),
                max_final_share=float(tail.max()), first_support_loss_s=float(times[~support][0]) if not support.all() else None,
                peak_requested_pelvis_m=float(((realized[:,0,0]-realized[0,0,0])*(2*side-1)).max()),
                passed=bool(support.all() and hold['duration_s']>=.5 and .4<=tail.mean()<=.6))


if __name__ == '__main__':
    cases = []
    for side in (0, 1):
        folder, _ = author(side, transfer_only=True)
        with np.load(folder/'motion.npz') as data:
            p = data['positions_y_up']
        np.testing.assert_allclose(p[:,7:9]-p[0,7:9], 0., atol=1e-9)
        x = (p[:,0,0]-p[0,0,0])*(2*side-1)
        assert np.isclose(x.max(), .045) and np.isclose(x[-1], 0)
        cases.extend((side, scale, legs, folder) for scale in (.85, 1., 1.15) for legs in (False, True))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, cases))
    (ROOT/'authored-results.json').write_text(json.dumps(results, indent=2)+'\n')
