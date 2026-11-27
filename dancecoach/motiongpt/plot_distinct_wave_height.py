"""Plot the generated and physically realized wrist height for wave 483."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
scores = root/'standing-set/chest-relative-d675-velocity0.125-distinct-step-support.json'
waves = [row for row in json.loads(scores.read_text()) if row['candidate']['skill']=='right-wave']
assert len(waves)==2

def right_height(pose):
    upper = pose[:,19]-pose[:,17]
    forearm = pose[:,21]-pose[:,19]
    length = np.linalg.norm(upper,axis=1).mean()+np.linalg.norm(forearm,axis=1).mean()
    return (upper[:,1]+forearm[:,1])/length

fig, axes = plt.subplots(2,1,figsize=(8,5.6),sharex=True,sharey=True,layout='constrained')
for ax,row in zip(axes,waves,strict=True):
    folder=(root/row['candidate']['trial']).parent
    fps=json.loads((folder/'generation.json').read_text())['fps']
    with np.load(folder/'motion.npz') as data:
        target=right_height(data['positions_y_up'])
    ax.plot(np.arange(len(target))/fps,target,color='#222222',label='Generated motion',lw=2)
    for key,color,label,style in [('baseline','#ac4515','Baseline','--'),('candidate','#007589','One-eighth feedback','-')]:
        with np.load(root/row[key]['trial']/'motion.npz') as data:
            ax.plot(data['time_s'],right_height(data['positions_y_up']),color=color,ls=style,label=label,lw=1.8)
    ax.axhline(0,lw=.7,color='#999999')
    ax.grid(axis='y',alpha=.18)
    ax.set_title(row['candidate']['build'].capitalize(),loc='left')
axes[0].legend(frameon=False,ncol=3,fontsize=9)
axes[1].set_xlabel('Time from start (s)')
fig.supylabel('Right wrist above shoulder (own arm lengths)')
fig.suptitle('How closely does the simulated wrist follow wave 483?',fontsize=14)
fig.savefig(scores.with_name('distinct-wave-483-height.png'),dpi=160)
