"""Screen source-gate survivors for an initially level two-shoe stance."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from omni_alignment import HERE, run
from pose_admission import first_pose_violation
from stance_reach import BASE, fit_stance
from world_reference import BODIES, reference

OUT = HERE/'omni-trunk-physics/level-shoe-screen'
FEET = [7,8,10,11]


def screen(rig, sources):
    model = mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    data = mj.MjData(model)
    mj.mj_kinematics(model,data)
    heights = data.xpos[[model.body('body_'+BODIES[i]).id for i in FEET],2]
    rows = []
    for src in sources:
        with np.load(HERE/src/'motion.npz') as archive:
            raw = archive['positions_y_up'][:1]
            _,ref = reference(model,raw,20)
        delta = ref[0,FEET,2]-heights
        # For any common vertical translation h, max |delta-h| >= half its range.
        rows.append(dict(source=src,source_sha256=sha256((HERE/src/'motion.npz').read_bytes()).hexdigest(),
                         raw_ankle_height_difference_cm=float(100*(raw[0,7,1]-raw[0,8,1])),
                         target_ankle_height_difference_cm=float(100*(ref[0,7,2]-ref[0,8,2])),
                         level_neutral_toe_bound_cm=float(50*np.ptp(delta))))
    return rows


def replay(job,head):
    build,rig,src = job
    model = mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    out = OUT/build/src.name
    kwargs = dict(planted=True,source_stance=True,feedback=False,lqr=False,center=False,cartesian=True,
                  hold=True,head_calibration=head)
    run(rig,src,out/'level',**kwargs)
    original = json.loads((out/'level/report.json').read_text())['installation_vertical_shift_m']
    with np.load(out/'level/trajectory.npz') as z:
        target = z['expected'][0]
        initial = z['qpos'][0]
    pose,dz,fit = fit_stance(model,initial,target,True)
    run(rig,src,out/'articulated',installed_hold=(pose,original+dz),**kwargs)
    result = {}
    for mode in ['level','articulated']:
        r = json.loads((out/mode/'report.json').read_text())
        with np.load(out/mode/'trajectory.npz') as z:
            violation = first_pose_violation(model,mj.MjData(model),z['qpos'],z['time_s'])
            result[mode] = dict(peak_cm=r['tracking']['peak_cm'],fit_peak_cm=r['fit']['peak_cm'],
                sole_only_steps=r['sole_only_steps'],steps=r['steps'],first_pose_violation=violation,
                min_final_second_load_fractions=(z['load_N'][-1000:,:2].min(axis=0)/(model.body_mass.sum()*9.81)).tolist())
    return dict(build=build,rig_sha256=sha256((rig/'actuated_model.xml').read_bytes()).hexdigest(),
                source=str(src.relative_to(HERE)),extra_source_height_cm=dz*100,fit=fit,holds=result)


if __name__ == '__main__':
    sources = sorted({s for p in HERE.glob('*/screen.json') for s in json.loads(p.read_text()).get('candidates',[])})
    rigs = {p.parent.parent.name:Path(json.loads(p.read_text())['rig']) for p in BASE.glob('*/*/report.json')}
    screens = {build:screen(rig,sources) for build,rig in rigs.items()}
    viable = [src for i,src in enumerate(sources) if all(rows[i]['level_neutral_toe_bound_cm']<1 for rows in screens.values())]
    OUT.mkdir(exist_ok=True)
    (OUT/'screen.json').write_text(json.dumps(dict(assumptions='Flat floor, level ankle bodies, neutral toe hinges, identical left/right sole construction. One unrestricted common source height. A bound below threshold is necessary only.',rows=screens,survivors=viable),indent=2)+'\n')
    head = json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
    jobs = [(build,rig,HERE/src) for src in viable for build,rig in rigs.items()]
    with ProcessPoolExecutor(max_workers=3) as pool:
        trials = list(pool.map(partial(replay,head=head),jobs))
    (OUT/'holds.json').write_text(json.dumps(trials,indent=2)+'\n')
