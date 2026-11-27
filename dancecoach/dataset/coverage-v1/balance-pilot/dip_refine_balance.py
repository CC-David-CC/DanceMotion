"""Repeat accepted balance actions with half the integration step and identical source and controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from dip_guided_balance import read
from equilibrium_stance import installed_commands
from omni_alignment import HERE, run
from omni_replay_guides import digest
from verify_support_transfer import audit


def repeat(job):
    row,timestep_us,mass_seed=job
    n=row['native']
    original=HERE/n['trial']
    info=read(original/'report.json')
    rig=Path(info['rig'])
    src=Path(info['source'])
    xml=rig/'actuated_model.xml'
    assert n['action_pass'] and digest(xml)==n['physics_sha256']
    assert digest(src/'motion.npz')==n['original_sha256'] and digest(original/'plan.npz')==n['plan_sha256']
    tree=ET.parse(xml)
    old=float(tree.find('option').get('timestep'))
    dt=timestep_us/1e6 if mass_seed is None else old
    label=f'{timestep_us}us' if mass_seed is None else f'mass-{mass_seed}'
    out=original.with_name(original.name+'-'+label)
    modified=out/'rig'
    modified.mkdir(exist_ok=True,parents=True)
    if mass_seed is None:
        if not np.isclose(old,2*dt,rtol=0,atol=1e-12):
            raise ValueError('Each refinement must halve the timestep of the saved trial')
        tree.find('option').set('timestep',str(dt))
        tree.write(modified/'actuated_model.xml')
        shutil.copyfile(rig/'report.json',modified/'report.json')
    else:
        from dart_mass_trials import build_rig
        build_rig(rig,modified,mass_seed)
    shutil.copyfile(original/'plan.npz',out/'plan.npz')
    with np.load(out/'plan.npz') as z:
        run(modified,src,out,True,False,False,False,False,True,motion_contacts=True,
            head_calibration=info['head_calibration_chest_local'],prepared_qpos=z['qpos'],planned_torques=z['torque_nm'],
            moving_start=(z['qpos'][0],installed_commands(original,z),info['installation_vertical_shift_m'],info['loaded_start_transition_s']))
    check=dict(rig_sha256=digest(modified/'actuated_model.xml'),source_sha256=n['original_sha256'],plan_sha256=n['plan_sha256'])
    (out/'check.json').write_text(json.dumps(check,indent=2)+'\n')
    measured=audit(out)
    assert measured['steps']==round(old/dt)*n['steps']
    with np.load(original/'trajectory.npz') as a,np.load(out/'trajectory.npz') as b:
        np.testing.assert_allclose(a['time_s'],b['time_s'],atol=1e-10)
        np.testing.assert_allclose(a['generated'],b['generated'],atol=1e-9)
        difference=float(1000*np.linalg.norm(b['actual']-a['actual'],axis=2).max())
    return dict(build=n['build'],fit_generated=True,native=measured,original_trial=n['trial'],
                original_native_sha256=n['native_trajectory_sha256'],peak_joint_difference_at_50hz_mm=difference,
                **({'mass_seed':mass_seed} if mass_seed is not None else {}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    variant=p.add_mutually_exclusive_group()
    variant.add_argument('--timestep-us',type=int,choices=[250,500],default=500)
    variant.add_argument('--mass-seed',type=int,help='Keep the native timestep and redistribute segment mass once before replay')
    p.add_argument('--build',help='Repeat only this rig')
    p.add_argument('--clip',help='Repeat only this saved source clip')
    args=p.parse_args()
    comparison=args.comparison
    selected=[r for r in read(comparison) if r['native']['action_pass']
              and (args.build is None or r['build']==args.build)
              and (args.clip is None or Path(r['native']['source']).name==args.clip)]
    if not selected:
        p.error('No matching native action')
    with ProcessPoolExecutor(max_workers=min(3,len(selected))) as pool:
        rows=list(pool.map(repeat,[(r,args.timestep_us,args.mass_seed) for r in selected]))
    variant=f'{args.timestep_us}us' if args.mass_seed is None else f'mass-{args.mass_seed}'
    tag='-'.join(str(x) for x in [args.clip,args.build,variant] if x)
    comparison.with_name(comparison.stem+'-'+tag+'.json').write_text(json.dumps(rows,indent=2)+'\n')
    print([(r['build'],r['native']['action_pass'],r['native']['max_source_error_cm']) for r in rows])
