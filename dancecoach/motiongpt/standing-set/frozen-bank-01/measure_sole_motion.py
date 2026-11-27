"""Repeat the revised small-rig wave and measure sole/floor tangential speed at 1 kHz."""
import json
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

bank = Path(__file__).resolve().parent
source = bank/'right-wave-261125714'
reference = next((source/'diagnostics/lumbar-high-damping').glob('*body0.9*/motion.npz'))
controller = bank.parents[1]/'track_arms.py'
sys.path.insert(0,str(controller.parent))
rows = []
raw_contacts = []
step = mj.mj_step
scratch = None


def measure_step(model,data):
    global scratch, geoms, toes, floor, jac
    step(model,data)
    if scratch is None:
        scratch = mj.MjData(model)
        floor = model.geom('floor').id
        geoms = {i:side for side,name in enumerate(('left','right')) for i in range(model.ngeom)
                 if model.geom(i).name.startswith(f'sole_{name}_')}
        toes = [model.body(f'body_{side}_toe').id for side in ('left','right')]
        jac = np.empty((3,model.nv))
    mj.mj_copyData(scratch,model,data)
    mj.mj_forward(model,scratch)
    load = np.zeros(2)
    weighted_speed = np.zeros(2)
    wrench = np.zeros(6)
    for i,c in enumerate(scratch.contact):
        if floor not in c.geom:
            continue
        geom = next(g for g in c.geom if g!=floor)
        if geom not in geoms:
            continue
        mj.mj_contactForce(model,scratch,i,wrench)
        if wrench[0]<=0:
            continue
        side = geoms[geom]
        mj.mj_jac(model,scratch,jac,None,c.pos,model.geom_bodyid[geom])
        velocity = jac @ scratch.qvel
        normal = c.frame[:3]
        speed = np.linalg.norm(velocity - normal*np.dot(normal,velocity))
        weighted_speed[side] += wrench[0]*speed
        load[side] += wrench[0]
        raw_contacts.append((len(rows),side,geom,*c.pos,wrench[0],speed))
    speeds = np.divide(weighted_speed,load,out=np.zeros(2),where=load>0)
    rows.append((data.time,*load,*speeds,*scratch.xpos[toes,:2].ravel()))


with TemporaryDirectory() as tmp:
    target = Path(tmp)/'motion.npz'
    shutil.copyfile(source/'motion.npz',target)
    sys.argv=[str(controller),'--standing-target',str(target),'--standing-controller','--capture-hz','50',
              '--lateral-damping','700','--support-lean','--arm-gravity','--size-aware-gains','--reach-aware-ankles',
              '--body-scale','.9','--arm-ratio','1.05']
    mj.mj_step = measure_step
    try:
        runpy.run_path(str(controller),run_name='__main__')
    finally:
        mj.mj_step = step
    with np.load(next(target.parent.glob('standing-controller*/motion.npz'))) as replay, np.load(reference) as original:
        np.testing.assert_array_equal(replay['realized_qpos'],original['realized_qpos'])
        np.testing.assert_array_equal(replay['ground_normal_N_left_right_other'],original['ground_normal_N_left_right_other'])
samples = np.array(rows)
t,loads,speeds,xy = samples[:,0],samples[:,1:3],samples[:,3:5],samples[:,5:].reshape(-1,2,2)
dt = np.diff(t)
report = dict(trial=str(reference.parent.relative_to(bank)),sample_hz=1000,matched_saved_50hz_states=True,
              loaded_threshold_N=1,contact_speed_method='Normal-force-weighted mean material-point tangential speed against the stationary floor, per shoe. Integrated speed is cumulative path, not net displacement.',
              sides={})
for i,side in enumerate(('left','right')):
    loaded = loads[:,i]>1
    travel = np.linalg.norm(np.diff(xy[:,i],axis=0),axis=1)
    both = loaded[1:] & loaded[:-1]
    free = ~loaded[1:] & ~loaded[:-1]
    contact_path = np.where(both,(speeds[1:,i]+speeds[:-1,i])*dt/2,0)
    windows = np.convolve(contact_path,np.ones(250),mode='valid')
    start = int(windows.argmax())
    report['sides'][side] = dict(peak_quarter_second=dict(start_s=float(t[start]),end_s=float(t[start+250]),path_m=float(windows[start])),
        loaded_samples=int(loaded.sum()),samples=len(t),
        peak_toe_displacement_m=float(np.linalg.norm(xy[:,i]-xy[0,i],axis=1).max()),
        toe_path_loaded_m=float(travel[both].sum()),toe_path_unloaded_m=float(travel[free].sum()),
        toe_path_across_transitions_m=float(travel[~(both|free)].sum()),
        loaded_contact_tangential_path_m=float(contact_path.sum()),
        peak_loaded_contact_speed_m_s=float(speeds[loaded,i].max()))
out = reference.parent
np.savez_compressed(out/'sole-motion.npz',time_s=t,normal_N=loads,contact_speed_m_s=speeds,
                    toe_xy_m=xy,contacts=np.array(raw_contacts),contact_columns=['step','side','geom','x','y','z','normal_N','tangential_m_s'])
(out/'sole-motion.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
