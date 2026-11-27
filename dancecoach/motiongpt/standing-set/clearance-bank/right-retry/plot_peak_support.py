"""Plot the sustained false rise and the comparison affected by an absent peak sample."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
data=json.loads((here/'peak-support.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(10,6),sharey=True,layout='constrained')
for column,take in enumerate(('original','retry')):
    for row,(layout,side) in enumerate((('original','left'),('rotated','right'))):
        trace,=[t for t in data['traces'] if (t['layout'],t['side'],t['take'])==(layout,side,take)]
        ax=axes[row,column]
        times=np.array(trace['times'])
        model=np.array(trace['model'],dtype=float)
        ax.plot(times,trace['world'],'o-',color='#12695a',label='Simulated wrist',markersize=4)
        ax.plot(times,model,'s--',color='#a44d07',label='Model estimate',markersize=4)
        missing=~np.isfinite(model)
        ax.plot(times[missing],np.array(trace['world'])[missing],'o',ms=11,mfc='none',mec='black',label='Estimate missing')
        ax.axhline(0,color='gray',lw=.7)
        ax.set_title(f'{take.capitalize()} · {side} wrist · {layout} cameras')
        ax.set_xlabel('Seconds in this take')
        if column==0:
            ax.set_ylabel('Height above shoulder\n(physical arm lengths)')
        ax.grid(axis='y',alpha=.2)
fig.legend(*axes[1,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
fig.savefig(here/'peak-support.png',dpi=145)
