"""Retain every generated clip and screen before passing a target to physics."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from run_standing_suite import measure, wave_counts

prompts = [
    'Generate motion: a person stands perfectly still from the waist down, feet planted side by side, and waves their right hand twice.',
    'Generate motion: standing still in one spot, the person lifts the right forearm and waves the right hand twice while the left arm hangs still.',
    'Generate motion: both feet stay firmly planted. The person waves hello twice with the right hand without stepping or turning.',
]
rows = []
for index in range(9):
    seed = 261125910 + index
    prompt = prompts[index % len(prompts)]
    name = f'planted-wave-{seed}'
    folder = here / name
    folder.mkdir(exist_ok=True)
    cmd = shlex.join(['../legacy/bin/python', '../generate.py', '../'+name, '--seed', str(seed), '--prompt', prompt])
    if not all((folder / f).is_file() for f in ('motion.npz', 'generation.json')):
        subprocess.run(['ssh', 'llm-60', f'cd dancecoach-motion/MotionGPT && if [ ! -s ../{name}/generation.json ]; then HF_HUB_OFFLINE=1 {cmd}; fi'], check=True)
        subprocess.run(['rsync', '-a', f'llm-60:dancecoach-motion/{name}/', str(folder)+'/'], check=True)
    meta = json.loads((folder/'generation.json').read_text())
    assert meta['seed'] == seed and meta['prompt'] == prompt
    with np.load(folder/'motion.npz') as archive:
        pose = archive['positions_y_up']
    assert len(pose) == meta['frames'] and np.isfinite(pose).all()
    feet = pose[:, 10:12, :][:, :, [0, 2]]
    drift = np.linalg.norm(feet-feet[:1], axis=2).max(axis=0)
    screen = measure('right-wave', pose)
    lateral = pose[0, 2]-pose[0, 1]
    lateral[1] = 0
    lateral /= np.linalg.norm(lateral)
    left = wave_counts((pose[:,20]-pose[:,16]) @ lateral, pose[:,20,1] > pose[:,18,1])
    passed = bool(screen['in_place'] and screen['action_pass'] and not any(left) and drift.max() <= .01)
    rows.append(dict(seed=seed, frames=len(pose), pose_sha256=hashlib.sha256(pose.tobytes()).hexdigest(),
                     toe_peaks_mm=(1000*drift).tolist(), left_half_excursions=left, movement=screen, passed=passed))
    (here/'scores.json').write_text(json.dumps(dict(toe_limit_mm=10, trials=rows), indent=2)+'\n')
    print(seed, rows[-1]['toe_peaks_mm'], passed, flush=True)
