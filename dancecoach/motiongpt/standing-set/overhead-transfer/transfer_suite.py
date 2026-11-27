"""Matched original and bilateral head-relative targets on archived single raises."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

out=Path(__file__).resolve().parent
motiongpt=out.parents[1]
root=motiongpt.parent
sys.path.insert(0,str(motiongpt))
from run_standing_suite import measure
from body_size import baseline_equivalent_pose

def read(path):
    return json.loads(path.read_text())

def clearance(p,s):
    length=np.linalg.norm(p[:,18+s]-p[:,16+s],axis=1)+np.linalg.norm(p[:,20+s]-p[:,18+s],axis=1)
    return (p[:,20+s,1]-p[:,15,1])/length

def adjusted_pose(p,gaps):
    corrected=p.copy()
    for s in range(2):
        shoulder,elbow,wrist,head=p[:,[16+s,18+s,20+s,15]].transpose(1,0,2)
        v=wrist-shoulder
        reach=np.linalg.norm(v,axis=1)
        length=np.linalg.norm(elbow-shoulder,axis=1)+np.linalg.norm(wrist-elbow,axis=1)
        gap=(head[:,1]-shoulder[:,1])/length
        fraction=np.clip(v[:,1]/length/np.maximum(gap,1e-6),0,1)
        desired=v[:,1]+fraction**2*(3-2*fraction)*(gaps[s]-gap)*length
        axes=np.cross(v,[0.,1.,0.])
        valid=np.linalg.norm(axes,axis=1)>1e-7
        delta=np.arcsin(np.clip(desired[valid]/reach[valid],-1,1))-np.arcsin(np.clip(v[valid,1]/reach[valid],-1,1))
        rot=Rotation.from_rotvec(axes[valid]* (delta/np.linalg.norm(axes[valid],axis=1))[:,None])
        for joint in (18+s,20+s):
            corrected[valid,joint]=shoulder[valid]+rot.apply(p[valid,joint]-shoulder[valid])
    return corrected

def compare(job):
    digest,record,side,rig=job
    scale,arm,thigh,torso=rig
    folder=out/'archive'/digest/str(scale)
    source=root/record
    meta=read(source)
    with np.load(source.with_name('motion.npz')) as a:
        p=np.ascontiguousarray(a['positions_y_up'],dtype='<f8')
    header=json.dumps([meta['fps'],list(p.shape)],separators=(',',':'))
    assert hashlib.sha256(header.encode()+b'\n'+p.tobytes()).hexdigest()==digest
    s=int(side=='right')
    orig=clearance(p,s)
    source_action=measure('raise-'+side,p)
    rows=[]
    for mode in ('original','adjusted'):
        dst=folder/mode
        dst.mkdir(parents=True,exist_ok=True)
        target=dst/'motion.npz'
        if mode=='original':
            target.write_bytes(source.with_name('motion.npz').read_bytes())
        else:
            with np.load(source.with_name('motion.npz')) as a:
                arrays=dict(a)
            arrays['positions_y_up']=adjusted_pose(p,gaps)
            np.savez_compressed(target,**arrays)
        with (dst/'controller.log').open('w') as log:
            subprocess.run([sys.executable,str(motiongpt/'track_arms.py'),'--standing-target',str(target),
                '--body-scale',str(scale),'--arm-ratio',str(arm),'--thigh-ratio',str(thigh),'--torso-ratio',str(torso),
                *protocol['flags']],stdout=log,stderr=log,check=True)
        run=next(dst.glob('standing-controller-*'))
        if mode=='original':
            model=mujoco.MjModel.from_xml_path(str(run/'actuated_model.xml'))
            data=mujoco.MjData(model)
            mujoco.mj_forward(model,data)
            gaps=[]
            for part in ('left','right'):
                sh,el,wr,head=[data.body('body_'+n).xpos for n in (part+'_shoulder',part+'_elbow',part+'_wrist','head')]
                gaps.append((head[2]-sh[2])/(np.linalg.norm(el-sh)+np.linalg.norm(wr-el)))
        with np.load(run/'motion.npz') as a:
            q=a['positions_y_up']
            clear=clearance(q,s)
            loads=a['ground_normal_N_left_right_other']
            supported=(loads[:,:2].sum(1)>0)&(loads[:,2]==0)
            action=measure('raise-'+side,baseline_equivalent_pose(q,scale,arm))
            sampled=np.interp(a['time_s'],np.arange(len(orig))/meta['fps'],orig)
            union=np.count_nonzero((sampled>0)|(clear>0))
            rows.append(dict(mode=mode,run=str(run.relative_to(out)),peak=float(clear.max()),
                interval_iou=np.count_nonzero((sampled>0)&(clear>0))/union if union else None,
                peak_side_correct=action['action_pass'],in_place=action['in_place'],
                supported_samples=int(supported.sum()),frames=len(clear),
                passed=bool(action['action_pass'] and action['in_place'] and supported.all() and (clear.max()>0)==(orig.max()>0))))
    return dict(digest=digest,source=record,observed_side=side,scale=scale,source_peak=float(orig.max()),source_action=source_action,trials=rows)

groups=read(root/'dataset/motion-source-groups.json')
events=read(root/'dataset/wrist-events.json')['sources']
protocol=read(out.parent/'frozen-bank-02/protocol.json')
training_record='motiongpt/standing-set/frozen-bank-02/raise-left-261125911/generation.json'
development_digest,= [d for d, records in groups.items() if any(m['record']==training_record for m in records)]
jobs=[]
for digest,members in groups.items():
    record=members[0]['record']
    obs=events[digest]
    if 'raise-' not in record or len(obs)!=1 or not obs[0]['observed_rise_and_return'] or digest==development_digest:
        continue
    jobs.extend((digest,record,obs[0]['side'],rig) for rig in protocol['rigs'])
with ThreadPoolExecutor(5) as pool:
    results=list(pool.map(compare,jobs))
(out/'transfer-results.json').write_text(json.dumps(results,indent=2)+'\n')
for r in results:
    print(r['source'],r['scale'],[(t['passed'],round(t['peak'],3),t['supported_samples']==t['frames']) for t in r['trials']])
