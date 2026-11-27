"""Run the complete generated balance from its verified, motor-supported initial stance."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from equilibrium_stance import ROOT
from omni_alignment import HERE,run
from omni_support_wrench import assess
from pose_admission import first_pose_violation


def replay(job):
    report_path,load_start = job
    held = json.loads(report_path.read_text())
    src, rig = Path(held['source']), Path(held['rig'])
    out = report_path.parents[1]/('transfer-from-hold' if load_start else 'transfer-control')
    with np.load(report_path.parent/'static-fit.npz') as saved:
        start = (saved['qpos'], saved['motor_commands'], held['installation_vertical_shift_m'],.5)
    calibration = json.loads((HERE/'omni-alignment/neutral-head.json').read_text())
    run(rig,src,out,True,False,False,False,False,True,motion_contacts=True,
        head_calibration=calibration['neutral_ray'],moving_start=start if load_start else None)
    return score(report_path, load_start)


def score(report_path, load_start):
    held = json.loads(report_path.read_text())
    src, rig = Path(held['source']), Path(held['rig'])
    out = report_path.parents[1]/('transfer-from-hold' if load_start else 'transfer-control')
    result = json.loads((out/'report.json').read_text())
    m = mj.MjModel.from_xml_path(str(rig/'actuated_model.xml'))
    with np.load(out/'trajectory.npz') as z:
        if load_start:
            with np.load(report_path.parent/'static-fit.npz') as start:
                np.testing.assert_allclose(z['qpos'][0],start['qpos'],atol=3e-14,rtol=0.)
            assert abs(held['installation_vertical_shift_m']-result['installation_vertical_shift_m'])<1e-9
        t = z['time_s']
        forces = z['load_N']
        source_error = 100*np.linalg.norm(z['expected']-z['actual'],axis=-1).max(axis=1)
        nonsole = np.flatnonzero(forces[:,2]>0)
        single = (forces[:,0]>0)&(forces[:,1]==0)&(forces[:,2]==0)
        edge = np.flatnonzero(np.diff(np.r_[False,single,False]))
        intervals = edge.reshape(-1,2)*m.opt.timestep
        violation = first_pose_violation(m,mj.MjData(m),z['qpos'],t)
        source_record = next(r for r in json.loads((src.parents[1]/'screen.json').read_text())['rows']
                             if r['path']==str(src.relative_to(HERE)))
        source_times = np.arange(len(z['source_qpos']))/json.loads((src/'generation.json').read_text())['fps']
        support = assess(m,z['source_qpos'],source_times,'left',source_record['absolute']['hold']['interval_s'])
        return dict(build=report_path.parents[2].name,mode=out.name,source=str(src.relative_to(HERE)),
                    sample_error_cm={str(s):float(source_error[np.abs(t-s).argmin()]) for s in [0,.5,1.,2.,3.,4.,6.,9.8]},
                    fit_peak_cm=result['fit']['peak_cm'],peak_error_cm=float(source_error.max()),
                    sole_only_steps=result['sole_only_steps'],steps=result['steps'],
                    first_nonsole_load_s=float(nonsole[0]*m.opt.timestep) if len(nonsole) else None,
                    final_load_N=forces[-1].tolist(),longest_left_only_s=float(np.diff(intervals).max()) if len(intervals) else 0.,
                    fitted_support_checks=support,first_pose_violation=violation)


if __name__=='__main__':
    jobs = [(p,load_start) for p in sorted(ROOT.glob('mri-*/*/loaded-equilibrium/report.json'))
            for load_start in [False,True]]
    with ProcessPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(replay,jobs))
    (ROOT/'transfer.json').write_text(json.dumps(result,indent=2)+'\n')
