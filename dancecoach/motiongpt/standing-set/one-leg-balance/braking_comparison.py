"""Compare hip braking with its matched archived transfer in time and support coordinates."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from transfer_posture import here, measure

fig, axes = plt.subplots(2,2,figsize=(10,6),sharex=True,sharey='row',constrained_layout=True)
summary = []
for col, shoe in enumerate(('', 'flat-')):
    modes = [('', '', 'Earlier hip controller', '#9f4b37'), ('', 'brake-', 'Hip braking', '#24716d')]
    if shoe:
        modes.append(('level-', 'brake-', 'Braking + roll ankles', '#5957a7'))
    for level, brake, label, color in modes:
        rows = json.loads((here/f'{level}{shoe}hips-{brake}center-gated-results.json').read_text())
        for row in rows:
            metrics = measure(row)
            folder = here.parents[1]/row['physics']['trial']
            trace = json.loads((folder/'center.json').read_text())
            with np.load(folder/'motion.npz') as a:
                loads = a['ground_normal_N_left_right_other']
                t = a['time_s']
            supported = (loads[:,:2]>0).all(1) & (loads[:,2]==0)
            summary.append(dict(profile='flattened' if shoe else 'original',braking=bool(brake), roll_ankles=bool(level),
                                lift_started_s=row['gate']['opened_s'],
                                continuously_supported=bool(supported.all()),**metrics))
            if row['stance']!='left' or row['scale']!=1:
                continue
            before_loss = np.logical_and.accumulate(supported)
            margin = [np.nan if r['margin_m'] is None else r['margin_m']*100 for r in trace]
            axes[0,col].plot(t[before_loss],np.asarray(margin)[before_loss],color=color,label=label)
            axes[1,col].plot(t,loads[:,2],color=color)
    axes[0,col].axhline(.3,color='#555',linestyle=':',label='Required margin')
    axes[0,col].set_title('Flattened shoe control' if shoe else 'Original shoe')
    axes[1,col].set_xlabel('Simulation time (s)')
    for ax in axes[:,col]:
        ax.grid(alpha=.25)
axes[0,1].legend(fontsize=8)
axes[0,0].set_ylabel('Lateral contact margin during\ninitial two-foot support (cm)')
axes[1,0].set_ylabel('Other body parts’\nfloor load (N)')
fig.suptitle('Does earlier braking stabilize the transfer? Reference-size left stance')
fig.savefig(here.parents[2]/'site/6/hip-braking.png',dpi=135)
(here/'hip-braking-comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
