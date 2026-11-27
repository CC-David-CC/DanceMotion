"""Generate, retain and assemble a two-family MotionGPT ensemble bank at native rate."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import numpy as np

out=Path(__file__).resolve().parent
config=json.loads((out.parents[2]/'DanceMotion-Kimodo-Pilot/config.json').read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def generate(request):
    family,seed,instruction=request
    prompt='Generate motion: '+instruction
    name=f'{family}-{seed}'
    directory=out/name
    directory.mkdir(exist_ok=True)
    command=shlex.join(['../legacy/bin/python','../generate.py','../'+name,'--prompt',prompt,'--seed',str(seed)])
    if not (directory/'generation.json').exists() or not (directory/'motion.npz').exists():
        with (directory/'run.log').open('w') as log:
            subprocess.run(['ssh','llm-60',f'cd dancecoach-motion/MotionGPT && if [ ! -s ../{name}/generation.json ]; then HF_HUB_OFFLINE=1 {command}; fi'],check=True,stdout=log,stderr=log)
            subprocess.run(['rsync','-a',f'llm-60:dancecoach-motion/{name}/motion.npz',f'llm-60:dancecoach-motion/{name}/generation.json',str(directory)+'/'],check=True,stdout=log,stderr=log)
    meta=json.loads((directory/'generation.json').read_text())
    assert (meta['prompt'],meta['seed'],meta['fps'])==(prompt,seed,20)
    with np.load(directory/'motion.npz') as clip:
        p=clip['positions_y_up']
        assert p.shape==(meta['frames'],22,3) and np.isfinite(p).all()
    return dict(id=name,family=family,seed=seed,prompt=prompt,frames=len(p),motion_sha256=digest(directory/'motion.npz'),
                metadata_sha256=digest(directory/'generation.json'),checkpoint_sha256=meta['checkpoint_sha256'])

requests=[(f['id'],seed,f['prompt']) for f in config['families'] for seed in f['seeds']]
with ThreadPoolExecutor(max_workers=2) as pool:
    clips=list(pool.map(generate,requests))
assert len({c['seed'] for c in clips})==len(clips)==20
groups={}
for clip in clips:
    groups.setdefault(clip['motion_sha256'],[]).append(clip['id'])
duplicates=[ids for ids in groups.values() if len(ids)>1]
scenes=[]
for family in config['families']:
    members=[c for c in clips if c['family']==family['id']]
    for n in config['dancer_counts']:
        selected=members[:n]
        # Every retained scene tick references a native source tick. Keep all full clips separately.
        ticks=min(c['frames'] for c in selected)
        scene=out/'scenes'/f"{family['id']}-{n}"
        scene.mkdir(parents=True,exist_ok=True)
        tracks=[]
        states=[]
        for i,c in enumerate(selected):
            columns=min(n,4)
            offset=np.array([(i%columns-(columns-1)/2)*2.2,0,(i//columns)*2.2])
            with np.load(out/c['id']/'motion.npz') as data:
                xyz=data['positions_y_up'][:ticks].copy()
            offset-=xyz[0,0]*[1,0,1]
            states.append(xyz+offset)
            tracks.append(dict(id=f'dancer_{i+1:03d}',source=c['id'],source_sha256=c['motion_sha256'],translation_m=offset.tolist()))
        path=scene/'world-motion.npz'
        np.savez_compressed(path,positions_y_up=np.stack(states,axis=1),time_s=np.arange(ticks)/20)
        with np.load(path) as saved:
            for i,track in enumerate(tracks):
                with np.load(out/track['source']/'motion.npz') as source:
                    np.testing.assert_allclose(saved['positions_y_up'][:,i]-track['translation_m'],source['positions_y_up'][:ticks],atol=1e-7)
        record=dict(scene=scene.name,tracks=tracks,frames=ticks,fps=20,world_sha256=digest(path))
        (scene/'scene.json').write_text(json.dumps(record,indent=2)+'\n')
        scenes.append(record)
(out/'inventory.json').write_text(json.dumps(dict(generator='MotionGPT',physics='Kinematic generated targets',unique_source_motions=len(groups),identical_outputs=duplicates,clips=clips,scenes=scenes),indent=2)+'\n')
