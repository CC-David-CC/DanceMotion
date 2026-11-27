"""Compare commanded and realized head clearance at the source wrist peak."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np

out = Path(__file__).resolve().parent
bank = out.parent / 'frozen-bank-02'
protocol = json.loads((bank/'protocol.json').read_text())
clip = bank/'raise-left-261125911'
sys.path.insert(0,str(out.parents[1]))
from body_size import baseline_equivalent_pose
from run_standing_suite import measure

# Keep comparison runs beside this analysis so the frozen bank can still be rescored.
source_file = out/'motion.npz'
source_file.write_bytes((clip/'motion.npz').read_bytes())
with np.load(source_file) as source:
    pose = source['positions_y_up']
fps = json.loads((clip/'generation.json').read_text())['fps']
side = np.array([16,18,20,15])
def metrics(points):
    shoulder, elbow, wrist, head = points.transpose(1,0,2)
    length = np.linalg.norm(wrist-elbow,axis=1)+np.linalg.norm(elbow-shoulder,axis=1)
    return np.stack([(wrist[:,1]-shoulder[:,1])/length,(head[:,1]-shoulder[:,1])/length,
                     (wrist[:,1]-head[:,1])/length],axis=1)

reference = metrics(pose[:,side])
peak_s = reference[:,2].argmax()/fps

def evaluate(spec):
    rig,gain = spec
    scale,arm,thigh,torso = rig
    if gain == 1:
        folder = next(clip.glob(f'standing-controller-*-gravity-body{scale}-*'))
    else:
        subprocess.run([sys.executable,str(out.parents[1]/'track_arms.py'),'--standing-target',str(source_file),
            '--body-scale',str(scale),'--arm-ratio',str(arm),'--thigh-ratio',str(thigh),'--torso-ratio',str(torso),
            '--arm-gain-scale',str(gain),*protocol['flags']],check=True,stdout=subprocess.DEVNULL)
        folder = next(out.glob(f'standing-controller-*-arms{gain:g}x-arm-gravity-body{scale}-*'))
    model = mujoco.MjModel.from_xml_path(str(folder/'actuated_model.xml'))
    data = mujoco.MjData(model)
    ids = [model.body('body_'+s).id for s in ['left_shoulder','left_elbow','left_wrist','head']]
    def forward(q):
        data.qpos[:]=q
        mujoco.mj_forward(model,data)
        return data.xpos[ids][:,[0,2,1]].copy()
    with np.load(folder/'motion.npz') as run:
        times=run['time_s']
        measured=run['positions_y_up']
        actual=metrics(measured[:,side])
        np.testing.assert_allclose(metrics(np.array([forward(q) for q in run['realized_qpos']])),actual,atol=1e-7)
        arm_indices=[]
        for name,n in [('shoulder',4),('elbow',1)]:
            start=int(model.joint('joint_left_'+name).qposadr[0])
            arm_indices.extend(range(start,start+n))
        neutral=[]
        carried=[]
        for target,q in zip(run['targets_qpos'],run['realized_qpos']):
            for base,values in [(model.qpos0,neutral),(q,carried)]:
                mixed=base.copy()
                mixed[arm_indices]=target[arm_indices]
                values.append(forward(mixed))
        idx=int(np.argmin(abs(times-peak_s)))
        loads=run['ground_normal_N_left_right_other']
        action=measure('raise-left',baseline_equivalent_pose(measured,scale,arm))
        supported=np.all((loads[:,:2].sum(1)>0)&(loads[:,2]==0))
    stages=dict(source=reference[round(peak_s*fps)].tolist(),neutral_command=metrics(np.array(neutral))[idx].tolist(),
                carried_command=metrics(np.array(carried))[idx].tolist(),actual=actual[idx].tolist())
    return dict(scale=scale,gain=gain,time_s=times[idx],at_source_peak=stages,actual_max_clearance=actual[:,2].max(),
                above_head_samples=int((actual[:,2]>0).sum()),frames=len(times),sole_support=bool(supported),movement=action,
                run=str(folder.relative_to(out.parent)))

with ThreadPoolExecutor(3) as pool:
    results=list(pool.map(evaluate,[(rig,gain) for rig in protocol['rigs'] for gain in (1,1.25,1.75)]))
(out/'results.json').write_text(json.dumps(dict(columns=['wrist above shoulder','head above shoulder','wrist above head'],
    units='same-side arm lengths',source_peak_s=peak_s,results=results),indent=2)+'\n')
for r in results:
    print(r['scale'],r['gain'],r['actual_max_clearance'],r['above_head_samples'],r['sole_support'],r['movement']['in_place'],r['at_source_peak'])
