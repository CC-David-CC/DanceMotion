"""Independently replay the starting poses and moving joint coordinates for the three builds."""
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from equilibrium_stance import ROOT
from omni_alignment import HERE
from pose_admission import first_pose_violation
from world_reference import BODIES,calibrated_head,reference,sample


def check(folder,rig_sha,source_sha):
    report=json.loads((folder/'report.json').read_text())
    src=Path(report['source'])
    xml=Path(report['rig'])/'actuated_model.xml'
    assert sha256(xml.read_bytes()).hexdigest()==rig_sha
    assert sha256((src/'motion.npz').read_bytes()).hexdigest()==source_sha
    model=mj.MjModel.from_xml_path(str(xml))
    data=mj.MjData(model)
    ids=[model.body('body_'+name).id for name in BODIES]
    fps=json.loads((src/'generation.json').read_text())['fps']
    with np.load(src/'motion.npz') as raw:
        t, expected=reference(model,raw['positions_y_up'],fps)
    neutral=json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
    expected[:,13]=calibrated_head(model,expected,neutral)
    expected[:,:,2]+=report['installation_vertical_shift_m']
    if report['hold']:
        expected[:]=expected[0].copy()
    with np.load(folder/'trajectory.npz') as z:
        ticks=z['time_s']
        np.testing.assert_allclose(ticks,np.arange(len(ticks))*.02,atol=1e-9)
        truth=sample(t,expected,ticks)
        np.testing.assert_allclose(truth,z['expected'],atol=3e-7,rtol=0)
        actual=[]
        for pose in z['qpos']:
            data.qpos[:]=pose
            mj.mj_kinematics(model,data)
            actual.append(data.xpos[ids].copy())
        np.testing.assert_allclose(z['actual'],actual,atol=1e-8)
        errors=100*np.linalg.norm(actual-truth,axis=2)
        assert abs(errors.max()-report['tracking']['peak_cm'])<1e-4
        load=z['load_N']
        assert len(load)==round(ticks[-1]/model.opt.timestep)
        only_sole=(load[:,:2].sum(axis=1)>0)&(load[:,2]==0)
        violation=first_pose_violation(model,data,z['qpos'],ticks)
        worst=np.unravel_index(errors.argmax(),errors.shape)
        return dict(trial=str(folder.relative_to(ROOT)),rig_sha256=rig_sha,source_sha256=source_sha,
                    peak_joint=BODIES[worst[1]],peak_time_s=float(ticks[worst[0]]),peak_cm=float(errors.max()),
                    final_peak_cm=float(errors[-1].max()),pose_frames=len(ticks),native_steps=len(load),
                    both_shoes_loaded_steps=int((load[:,:2].min(axis=1)>0).sum()),sole_only_steps=int(only_sole.sum()),
                    first_pose_violation=violation,meets_position_gate=bool(errors.max()<1))


if __name__=='__main__':
    screened=json.loads((ROOT/'screen.json').read_text())
    rows=[]
    for hold in json.loads((ROOT/'holds.json').read_text()):
        src=hold['source']
        build=hold['build']
        selected=next(row for row in screened['rows'][build] if row['source']==src)
        for run in ['loaded-equilibrium','transfer-from-hold','transfer-control']:
            rows.append(check(ROOT/build/Path(src).name/run,hold['rig_sha256'],selected['source_sha256']))
    (ROOT/'verified.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('Checked',len(rows),'trials and',sum(row['pose_frames'] for row in rows),'saved poses.')
