"""Compare changing only stance ankle pressure feedback on matched physical references."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import mujoco as mj
from score import here, replay

base = 'level-flat-hips-brake-center-gated-results.json'
fig, axes = plt.subplots(3,1,figsize=(9,8),sharex=True,constrained_layout=True)
summary = []
hashes = {}
for mode, label in [('', 'Sole leveling'),('pressure-', 'Pressure feedback'),
                    ('swing-pitch-pressure-', 'Pressure + swing pitch')]:
    rows = json.loads((here/(mode+base)).read_text())
    for r in rows:
        folder = here.parents[1]/r['physics']['trial']
        scored = replay(folder)
        assert scored['motion_sha256']==r['physics']['motion_sha256']
        side = r['stance']
        hold = scored['stance'][side]
        meta = json.loads((folder/'report.json').read_text())
        identity = meta['target_sha256'], meta['rig_sha256']
        assert hashes.setdefault((side,r['scale']),identity) == identity
        summary.append(dict(stance=side,scale=r['scale'],mode=label,
                            opened_s=r['gate']['opened_s'], clear_s=hold['qualified_hold']['duration_s'],
                            upright_clear_s=hold['upright_within_15deg']['duration_s'],
                            physics_pass=hold['physics_pass'], impact_s=r['first_nonsole_load_s'],
                            final_double=scored['ended_double_support'],recorded_frames=scored['frames']))
        if side!='left' or r['scale']!=1:
            continue
        with np.load(folder/'motion.npz') as d:
            t = d['time_s']-r['gate']['opened_s']
            # Root orientation is a free-joint quaternion in MuJoCo wxyz order.
            q = d['realized_qpos'][:,3:7]
            tilt = np.degrees(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)))
            axes[0].plot(t,tilt,label=label)
            m=mj.MjModel.from_xml_path(str(folder/'actuated_model.xml'))
            sim=mj.MjData(m)
            floor=m.geom('floor').id
            sole=[g for g in range(m.ngeom) if m.geom(g).name.startswith('sole_right_')]
            clearance = []
            for pose in d['realized_qpos']:
                sim.qpos[:]=pose
                mj.mj_fwdPosition(m,sim)
                clearance.append(100*min(mj.mj_geomDistance(m,sim,floor,g,3.,None) for g in sole))
            axes[1].plot(t,clearance,label=label)
        if mode == 'swing-pitch-pressure-':
            trace = json.loads((folder/'pressure.json').read_text())
            elapsed = np.array([s['time_s'] for s in trace])-r['gate']['opened_s']
            for key,series_label in [('desired_offset_m','Requested'),('measured_offset_m','Measured')]:
                axes[2].plot(elapsed,100*np.array([s[key] for s in trace]),label=series_label)
for ax in axes:
    ax.set_xlim(0,6)
    ax.grid(alpha=.25)
    ax.legend()
axes[0].set_ylabel('Pelvis tilt (degrees)')
axes[1].axhline(3,color='#555',linestyle=':')
axes[1].set_ylim(-1,16)
axes[1].set_ylabel('Lowest point of free shoe (cm)')
axes[2].set_ylabel('Pressure offset from\nstance ankle (cm)')
axes[2].set_xlabel('Seconds since lift enabled')
fig.suptitle('Left-foot balance on the reference-size roll-ankle rig')
fig.savefig(here.parents[2]/'site/6/stance-pressure.png',dpi=135)
(here/'pressure-comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
