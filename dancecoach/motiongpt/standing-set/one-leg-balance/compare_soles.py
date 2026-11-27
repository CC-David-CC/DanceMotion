"""Inspect physical shoe contacts and center-of-mass travel on saved reference-size trials."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np

from score import here, rig

fig, axes = plt.subplots(2,1,figsize=(9,6),sharex=True,constrained_layout=True)
summary = []
for flat, ax in zip((False,True),axes):
    pattern = '*gravity-weight-shift-gated-left-center' + ('-flat-sole-control' if flat else '')
    folder, = (here/'load-gated-left').glob(pattern)
    xml = folder/'actuated_model.xml' if flat else rig
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    floor = m.geom('floor').id
    x = []
    with np.load(folder/'motion.npz') as data:
        times = data['time_s']
        for q in data['realized_qpos']:
            d.qpos[:] = q
            mj.mj_forward(m,d)
            pts = []
            for c in d.contact:
                if floor not in c.geom or not any(m.geom(g).name.startswith('sole_left') for g in c.geom):
                    continue
                # Geometry only here; actual loaded-contact margin comes from the physics loop.
                pts.append(c.pos[0])
            x.append((min(pts) if pts else np.nan,max(pts) if pts else np.nan,d.subtree_com[m.body('body_pelvis').id,0]))
    x=np.array(x)*100
    early = times <= .5
    summary.append(dict(profile='flattened' if flat else 'original',initial_half_second_median_contact_width_cm=float(np.nanmedian((x[:,1]-x[:,0])[early]))))
    ax.fill_between(times,x[:,0],x[:,1],color='#bddaca',label='Stance shoe contact range')
    ax.plot(times,x[:,0],lw=.9,color='#388663')
    ax.plot(times,x[:,2],lw=2,color='#653fa1',label='Whole-body center of mass')
    ax.set_ylabel('Lateral position (cm)')
    ax.set_title('Flattened shoe control' if flat else 'Original shoe',loc='left')
    ax.grid(alpha=.2)
axes[0].legend()
axes[1].set_xlabel('Simulation time (s)')
fig.suptitle('Left-foot transfer on the reference-size dancer')
out=here.parents[2]/'site/6/stance-contact.png'
fig.savefig(out,dpi=135)
(here/'stance-contact-width.json').write_text(json.dumps(summary,indent=2)+'\n')
