"""Stage distinct development targets on llm-60; preserve each sampled outcome."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import numpy as np

out = Path(__file__).resolve().parent
requests = [
    ('stand', 261125201, 'a person stands still with both arms at their sides.'),
    ('raise-right', 261125202, 'a standing person slowly lifts the right hand overhead and lowers it.'),
    ('raise-left', 261125203, 'a standing person slowly lifts the left hand overhead and lowers it.'),
    ('open-arms', 261125204, 'a person standing in place opens both arms wide and brings them back down.'),
]
summary = []
for name, seed, instruction in requests:
    prompt = 'Generate motion: ' + instruction
    remote = f'standing-{seed}'
    local = out/name
    local.mkdir(exist_ok=True)
    if not (local/'motion.npz').exists():
        command = shlex.join(['../legacy/bin/python','../generate.py','../'+remote,'--prompt',prompt,'--seed',str(seed)])
        subprocess.run(['ssh','llm-60', f'cd dancecoach-motion/MotionGPT && if [ ! -s ../{remote}/generation.json ]; then HF_HUB_OFFLINE=1 {command}; fi'],check=True)
        for filename in ('generation.json','motion.npz'):
            subprocess.run(['scp',f'llm-60:dancecoach-motion/{remote}/{filename}',str(local)],check=True)
    meta=json.loads((local/'generation.json').read_text())
    assert meta['prompt']==prompt and meta['seed']==seed
    pos=np.load(local/'motion.npz')['positions_y_up']
    assert pos.shape==(meta['frames'],22,3) and np.isfinite(pos).all()
    wrist_height=pos[:,[20,21],1]-pos[:,[16,17],1]
    summary.append(dict(clip=name,seed=seed,frames=len(pos),source_sha256=hashlib.sha256((local/'motion.npz').read_bytes()).hexdigest(),
                        max_horizontal_pelvis_displacement_m=float(np.linalg.norm((pos[:,0]-pos[0,0])[:,[0,2]],axis=1).max()),
                        left_right_wrist_height_range_m=np.ptp(wrist_height,axis=0).tolist(),
                        left_right_peak_wrist_above_shoulder_m=wrist_height.max(axis=0).tolist()))
(out/'inventory.json').write_text(json.dumps(summary,indent=2)+'\n')
