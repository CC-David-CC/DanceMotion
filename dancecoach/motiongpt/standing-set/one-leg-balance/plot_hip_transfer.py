"""Plot the reference-size left transfer before and through loss of support."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from score import here

fig, axes = plt.subplots(2,2,figsize=(10,6),sharex=True,sharey='row',constrained_layout=True)
for col, shoe in enumerate(('', 'flat-')):
    for hips, label, color in [('', 'Neutral hip target', '#2a7067'),('hips-', 'Added hip roll', '#a44b35')]:
        rows = json.loads((here/f'{shoe}{hips}center-gated-results.json').read_text())
        row, = [r for r in rows if r['stance']=='left' and r['scale']==1]
        folder = here.parents[1]/row['physics']['trial']
        with np.load(folder/'motion.npz') as a:
            t, pose, loads = (a[k] for k in ('time_s','positions_y_up','ground_normal_N_left_right_other'))
        stop = t <= 5
        travel = pose[:,7,0] - pose[:,0,0]
        axes[0,col].plot(t[stop],100*(travel[stop]-travel[0]),color=color,label=label)
        axes[1,col].plot(t[stop],loads[stop,2],color=color)
    axes[0,col].set_title('Flattened shoe control' if shoe else 'Original shoe')
    axes[1,col].set_xlabel('Simulation time (s)')
    for ax in axes[:,col]:
        ax.grid(alpha=.25)
axes[0,0].legend()
axes[0,0].set_ylabel('Pelvis travel toward stance\nrelative to ankle (cm)')
axes[1,0].set_ylabel('Other body parts’\nfloor load (N)')
fig.suptitle('What happens when the controller rolls both hips toward the standing foot?')
fig.savefig(here.parents[2]/'site/6/hip-transfer.png',dpi=135)
