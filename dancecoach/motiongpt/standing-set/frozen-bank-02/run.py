"""Run the registered seeds on llm-60 and simulate every resulting clip on both rigs."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

bank = Path(__file__).resolve().parent
controller = bank.parents[1]/'track_arms.py'
spec = json.loads((bank/'protocol.json').read_text())
for path,expected in spec['files'].items():
    assert hashlib.sha256((bank.parents[3]/path).read_bytes()).hexdigest()==expected,path


def simulate(folder,scale,arms,thigh,torso):
    trial = folder/f'standing-controller-50hz-d675-arm-gravity-body{scale}-arm{arms}-thigh{thigh}-shin1.0-torso{torso}-scaled-gains-reach-aware-ankles-quadratic-lean'
    if (trial/'report.json').is_file():
        return
    with (folder/f'physics-{scale}.log').open('w') as log:
        subprocess.run([sys.executable,str(controller),'--standing-target',str(folder/'motion.npz'),
                        '--body-scale',str(scale),'--arm-ratio',str(arms),'--thigh-ratio',str(thigh),'--torso-ratio',str(torso),*spec['flags']],check=True,stdout=log,stderr=log)


with ThreadPoolExecutor(4) as pool:
    pending = []
    for task in spec['tasks']:
        name = f"{task['skill']}-{task['seed']}"
        folder = bank/name
        folder.mkdir(exist_ok=True)
        remote = 'frozen-02-'+name
        command = shlex.join(['../legacy/bin/python','../generate.py','../'+remote,'--seed',str(task['seed']),'--prompt',task['prompt']])
        with (folder/'generation.log').open('a') as log:
            subprocess.run(['ssh','llm-60',f'cd dancecoach-motion/MotionGPT && if [ ! -s ../{remote}/generation.json ]; then HF_HUB_OFFLINE=1 {command}; fi'],stdout=log,stderr=log,check=True)
        for filename in ('generation.json','motion.npz'):
            if not (folder/filename).is_file():
                subprocess.run(['scp',f'llm-60:dancecoach-motion/{remote}/{filename}',str(folder)],check=True)
        generation = json.loads((folder/'generation.json').read_text())
        assert generation['seed']==task['seed'] and generation['prompt']==task['prompt']
        assert generation['checkpoint_sha256']==spec['checkpoint_sha256']
        pending.extend(pool.submit(simulate,folder,*rig) for rig in spec['rigs'])
    for job in pending:
        job.result()
