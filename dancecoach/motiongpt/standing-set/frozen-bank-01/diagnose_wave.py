"""Replay the failed wave with balance and arm-tracking alternatives after the frozen evaluation."""
import concurrent.futures
from pathlib import Path
import os
import subprocess
import sys

bank = Path(__file__).resolve().parent
controller = bank.parents[1]/'track_arms.py'
source = bank/'right-wave-261125714'
variants = {
    'lumbar': ['--support-lean'],
    'loaded-hips': ['--pelvis-feedback'],
    'world-arm': ['--world-arm-targets'],
    'stronger-arms': ['--stiffer-arms'],
    'hip-roll': ['--load-weighted'],
    'lateral-soft': ['--lateral-stiffness','500'],
    'lumbar-firm': ['--support-lean','--lateral-stiffness','1800'],
    'lumbar-high-damping': ['--support-lean','--lateral-damping','700'],
    'lumbar-firm-damped': ['--support-lean','--lateral-stiffness','1800','--lateral-damping','700'],
    'hips-firm-damped': ['--pelvis-feedback','--lateral-stiffness','1800','--lateral-damping','700'],
    'lateral-firm': ['--lateral-stiffness','1500'],
}

def run(item):
    name,flags = item
    folder = source/'diagnostics'/name
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/'motion.npz').exists():
        os.link(source/'motion.npz',folder/'motion.npz')
    if list(folder.glob('standing-controller*/report.json')):
        return
    with (folder/'simulation.log').open('w') as log:
        subprocess.run([sys.executable,str(controller),'--standing-target',str(folder/'motion.npz'),
                        '--standing-controller','--capture-hz','50','--lateral-damping','450',
                        '--arm-gravity','--size-aware-gains','--reach-aware-ankles',
                        '--body-scale','.9','--arm-ratio','1.05',*flags],stdout=log,stderr=log,check=True)

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(run,variants.items()))
