"""Test preserving an above-head event when two rigs use different head landmarks."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]))
from run_standing_suite import measure
from body_size import baseline_equivalent_pose

bank=out.parent/'frozen-bank-02'
source=bank/'raise-left-261125911/motion.npz'
protocol=json.loads((bank/'protocol.json').read_text())
results=json.loads((out/'results.json').read_text())
rows=[]
for rig in protocol['rigs']:
    scale,arm,thigh,torso=rig
    base=next(r for r in results['results'] if r['scale']==scale and r['gain']==1)
    folder=out/f'head-relative-{scale}'
    folder.mkdir(exist_ok=True)
    with np.load(source) as a:
        arrays=dict(a)
    p=arrays['positions_y_up'].copy()
    upright_gap=base['at_source_peak']['neutral_command'][1]
    for frame in p:
        shoulder,elbow,wrist,head=frame[[16,18,20,15]]
        v=wrist-shoulder
        reach=np.linalg.norm(v)
        length=np.linalg.norm(elbow-shoulder)+np.linalg.norm(wrist-elbow)
        gap=(head[1]-shoulder[1])/length
        # Ramp from zero correction at shoulder height to full correction at head height.
        fraction=np.clip(v[1]/length/max(gap,1e-6),0,1)
        blend=fraction*fraction*(3-2*fraction)
        desired=v[1]+blend*(upright_gap-gap)*length
        axis=np.cross(v,[0.,1.,0.])
        if np.linalg.norm(axis)<1e-7: continue
        delta=np.arcsin(np.clip(desired/reach,-1,1))-np.arcsin(np.clip(v[1]/reach,-1,1))
        rotation=Rotation.from_rotvec(axis/np.linalg.norm(axis)*delta)
        frame[[18,20]]=shoulder+rotation.apply(frame[[18,20]]-shoulder)
    arrays['positions_y_up']=p
    np.savez_compressed(folder/'motion.npz',**arrays)
    subprocess.run([sys.executable,str(out.parents[1]/'track_arms.py'),'--standing-target',str(folder/'motion.npz'),
                    '--body-scale',str(scale),'--arm-ratio',str(arm),'--thigh-ratio',str(thigh),'--torso-ratio',str(torso),
                    *protocol['flags']],check=True,stdout=subprocess.DEVNULL)
    run=next(folder.glob('standing-controller-*'))
    with np.load(run/'motion.npz') as a:
        q=a['positions_y_up']
        arm_length=np.linalg.norm(q[:,20]-q[:,18],axis=1)+np.linalg.norm(q[:,18]-q[:,16],axis=1)
        clear=(q[:,20,1]-q[:,15,1])/arm_length
        load=a['ground_normal_N_left_right_other']
        support=(load[:,:2].sum(1)>0)&(load[:,2]==0)
        action=measure('raise-left',baseline_equivalent_pose(q,scale,arm))
        rows.append(dict(scale=scale,run=str(run.relative_to(out)),peak_clearance=float(clear.max()),
            above_head_samples=int((clear>0).sum()),frames=len(clear),supported_samples=int(support.sum()),movement=action))
(out/'retarget-results.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)
