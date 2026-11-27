"""Compare elbow candidates on the smaller dancer's first missing wave sample."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
capture, = (root/'motiongpt/standing-set/candidates/right-wave-261125451').glob('*body0.9*/blender-views')
directory = capture/'size-test'
views=json.loads((capture/'calibration-and-joints.json').read_text())['views']
fig, axes = plt.subplots(1,2,figsize=(7,3.8),layout='constrained')
with np.load(directory/'arm-paired-patch-predictions.npz') as first, np.load(directory/'arm-recovered-predictions.npz') as second:
    i, = np.flatnonzero(second['frame_indices']==60)
    assert second['rescued'][i]
    for ax,view in zip(axes,['front','oblique']):
        ax.imshow(plt.imread(directory/view/'frame-0061.png'))
        truth=np.array(views[view]['pixels'])[60,19]
        first_point=first[view+'_pixels'][i,1]
        recovered=second[view+'_pixels'][i,1]
        ax.scatter(*truth,s=105,facecolors='none',edgecolors='cyan',label='Simulated elbow')
        ax.plot(*first_point,'x',color='#ffa340',ms=10,label='First estimate')
        ax.plot(*recovered,'+',color='white',ms=9,label='Recovered')
        ax.set_xlim(truth[0]-48,truth[0]+48)
        ax.set_ylim(truth[1]+48,truth[1]-48)
        ax.set_title(view.capitalize())
        ax.axis('off')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=3,labelcolor='#222',facecolor='#999')
fig.savefig(root/'site/6/wave-elbow-recovery.png',dpi=150)
