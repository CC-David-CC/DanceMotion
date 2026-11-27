"""Test whether the same target path is trackable with additional time for the actuators."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

bank = Path(__file__).resolve().parent
source = bank/'right-wave-261125714'
native = source/'motion.npz'
pose = np.load(native)['positions_y_up']
digest = hashlib.sha256(native.read_bytes()).hexdigest()

def run(multiplier):
    folder = source/'diagnostics'/f'tempo-{multiplier}'
    folder.mkdir(parents=True,exist_ok=True)
    # Same first and last pose, with interpolation on the generator's native 20 Hz grid.
    source_grid = np.linspace(0,len(pose)-1,round((len(pose)-1)/multiplier)+1)
    slowed = np.stack([np.interp(source_grid,np.arange(len(pose)),axis) for axis in pose.reshape(len(pose),-1).T],axis=1)
    np.savez_compressed(folder/'motion.npz',positions_y_up=slowed.reshape(-1,22,3),source_frame=source_grid)
    (folder/'derivation.json').write_text(json.dumps(dict(parent_sha256=digest,requested_speed=multiplier,
        actual_speed=(len(pose)-1)/(len(source_grid)-1),fps=20,method='linear time resampling of native joint positions'),indent=2)+'\n')
    with (folder/'simulation.log').open('w') as log:
        subprocess.run([sys.executable,str(bank.parents[1]/'track_arms.py'),'--standing-target',str(folder/'motion.npz'),
                        '--standing-controller','--capture-hz','50','--lateral-damping','450','--arm-gravity',
                        '--size-aware-gains','--reach-aware-ankles','--body-scale','.9','--arm-ratio','1.05'],
                       check=True,stdout=log,stderr=log)

if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run,(.9,.8,.7,.6)))
