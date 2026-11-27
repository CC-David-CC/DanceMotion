"""Generate a presplit bank, retain repeats, simulate with the common standing controller."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess
import sys
import numpy as np
from raise_labels import audit
from hold_timing import audit as audit_hold_timing

here=Path(__file__).resolve().parent
bank=here.parent
motion=bank.parent
runs=[]
for i,(split,side) in enumerate([('train','left'),('train','right'),('train','left'),('train','right'),('validation','left'),('validation','right'),('test','left'),('test','right')]):
    seed=2611252101+i
    prompt=f'Generate motion: a standing person raises the {side} hand above the shoulder, pauses, then lowers it to their side.'
    runs.append(dict(seed=seed,side=side,split=split,prompt=prompt))
(here/'protocol.json').write_text(json.dumps(runs,indent=2)+'\n')
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

seen={}
for p in bank.rglob('generation.json'):
    src=p.parent/'motion.npz'
    if here not in p.parents and src.exists():
        with np.load(src) as f:
            seen[digest(f['positions_y_up'])]=str(src.relative_to(bank))
rows=[]
for job in runs:
    seed,side=job['seed'],job['side']
    name=f'clearance-{seed}'
    folder=here/name
    folder.mkdir(exist_ok=True)
    command=shlex.join(['../legacy/bin/python','../generate.py','../'+name,'--seed',str(seed),'--prompt',job['prompt']])
    if not (folder/'generation.json').exists() or not (folder/'motion.npz').exists():
        subprocess.run(['ssh','llm-60',f'cd dancecoach-motion/MotionGPT && if [ ! -s ../{name}/generation.json ]; then HF_HUB_OFFLINE=1 {command}; fi'],check=True)
        for filename in ('motion.npz','generation.json'):
            subprocess.run(['scp',f'llm-60:dancecoach-motion/{name}/{filename}',folder],check=True)
    gen=json.loads((folder/'generation.json').read_text())
    assert gen['seed']==seed and gen['prompt']==job['prompt']
    with np.load(folder/'motion.npz') as f:
        sha=digest(f['positions_y_up'])
    duplicate=seen.setdefault(sha,name)
    sim=folder/'standing-controller-50hz-d450-world-arms2x'
    if not (sim/'report.json').exists():
        args=['--standing-skill','raise-'+side,'--standing-controller','--standing-target',str(folder/'motion.npz'),'--capture-hz','50','--lateral-damping','450','--world-arm-targets','--stiffer-arms']
        subprocess.run([sys.executable,motion/'track_arms.py',*args],stdout=(folder/'simulation.log').open('w'),check=True)
    with np.load(sim/'motion.npz') as f:
        xyz=f['positions_y_up']
        times=f['time_s']
        force=f['ground_normal_N_left_right_other']
    assert np.allclose(np.diff(times),.02) and np.isfinite(xyz).all()
    peaks=xyz[:,20:22,1]-xyz[:,16:18,1]
    idx=int(side=='right')
    report=json.loads((sim/'report.json').read_text())
    row=dict(**job,native_positions_sha256=sha,duplicate_of=None if duplicate==name else duplicate,
             realized_file_sha256=hashlib.sha256((sim/'motion.npz').read_bytes()).hexdigest(),
             ticks=len(times),above_ticks=(peaks>0).sum(axis=0).tolist(),
             peak_m=peaks.max(axis=0).tolist(),rising_crossings=int(np.sum(np.diff((peaks[:,idx]>0).astype(int))==1)),
             feet_loaded_fraction=float(np.mean(force[:,:2].sum(axis=1)>0)),minimum_root_height_m=report['root_height_min_m'])
    rows.append(row)
    (here/'inventory.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(name,job['split'],row['above_ticks'],row['duplicate_of'],flush=True)

audit()
audit_hold_timing()
