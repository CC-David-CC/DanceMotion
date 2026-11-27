"""Qualify one untrimmed DiP proposal per side across the same three physical rigs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


from omni_alignment import HERE, run
from level_shoe_screen import screen
from equilibrium_stance import replay as load_initial
from support_transfer import replay as prepare, MissingSupportPolygon
from contact_inverse import MissingTerminalEquilibrium, replay as actuate
from verify_support_transfer import MODE, audit


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def qualified_rigs(comparison):
    rigs = {}
    for row in json.loads(comparison.read_text()):
        native = row.get('native')
        if native and native['original_pass']:
            rig = Path(json.loads((HERE/native['trial']/'report.json').read_text())['rig'])
            build = native['build']
            assert file_hash(rig/'actuated_model.xml')==native['physics_sha256']
            if build in rigs and rig!=rigs[build]:
                raise ValueError(f'Multiple qualified rigs named {build}')
            rigs[build]=rig
    if set(rigs)!={'mri-small','mri-baseline','mri-large'}:
        raise ValueError('Expected three qualified adult-MRI rigs')
    return rigs


def select(bank, output, comparison=None):
    rows = json.loads((bank/'screen.json').read_text())['rows']
    cases = [r for r in rows if r['passes_both']]
    rigs = {}
    if comparison:
        rigs=qualified_rigs(comparison)
    else:
        for path in (HERE/'omni-trunk-physics/level-shoe-screen').glob('mri-*/*/loaded-equilibrium/report.json'):
            rigs[path.parents[2].name] = Path(json.loads(path.read_text())['rig'])
    if len(rigs) != 3:
        raise ValueError('Expected three adult-MRI rigs')
    checks = {build:screen(rig, [r['path'] for r in cases]) for build, rig in rigs.items()}
    order = []
    for i, row in enumerate(cases):
        bound = max(result[i]['level_neutral_toe_bound_cm'] for result in checks.values())
        order.append(dict(source=row['path'], side=row['absolute']['stance'], max_neutral_bound_cm=bound,
                          hold_s=row['absolute']['hold']['duration_s'], slip_m=row['absolute']['max_stance_travel_m']))
    # The smallest worst-rig starting-height discrepancy is the first diagnostic.
    # The same source per side drives all three rigs, even when the bound is large.
    best = [min((r for r in order if r['side']==side), key=lambda r:(r['max_neutral_bound_cm'], r['slip_m'], r['source']))
            for side in sorted({r['side'] for r in order})]
    output.mkdir(exist_ok=True)
    (output/'selection.json').write_text(json.dumps(dict(checks=checks, ranking=order, selected=best), indent=2)+'\n')
    return [(output,build,rig,HERE/row['source']) for row in best for build,rig in rigs.items()]


def qualified_start(record):
    return (record['checked_native_states']==record['steps']+1 and record['first_pose_violation'] is None
            and record['sole_only_steps']==record['steps'] and min(record['min_load_fraction_each_foot'])>0
            and record['native_peak_cm']<1 and record['max_motor_capacity_fraction']<=1)


def simulate(job, *, check_start=False, support_template=None, minimize_start_peak=False):
    output, build, rig, src = job
    base = output/build/src.name
    head = json.loads((HERE/'omni-alignment/neutral-head.json').read_text())['neutral_ray']
    run(rig,src,base/'level',planted=True,source_stance=True,feedback=False,lqr=False,
        center=False,cartesian=True,hold=True,head_calibration=head)
    loaded_template=None
    if support_template:
        assert check_start and support_template['original_pass']
        assert support_template['physics_sha256']==file_hash(rig/'actuated_model.xml')
        poses=HERE/support_template['trial']/'native-poses.npz'
        assert file_hash(poses)==support_template['native_trajectory_sha256']
        with np.load(poses) as z:
            loaded_template=z['qpos'][0]
    start = load_initial(base/'level/report.json',loaded_shoes=True,level_start=False,limit_ball_angles=check_start,
                         loaded_template=loaded_template,minimize_peak=minimize_start_peak)
    report = dict(build=build,source=str(src.relative_to(HERE)),source_sha256=file_hash(src/'motion.npz'),
                  rig_sha256=file_hash(rig/'actuated_model.xml'),loaded_start=start)
    if check_start:
        if minimize_start_peak:
            report['minimize_start_peak']=True
        if support_template:
            report['shoe_template_trial']=support_template['trial']
            report['shoe_template_native_sha256']=support_template['native_trajectory_sha256']
        report['qualified_start']=qualified_start(start)
        report['start_native_sha256']=file_hash(base/'loaded-equilibrium/native-poses.npz')
        if not report['qualified_start']:
            report['rejection']='Installed standing pose failed native support, range, capacity or tracking checks'
            (base/'decision.json').write_text(json.dumps(report,indent=2)+'\n')
            return report
    try:
        prepare(base/'loaded-equilibrium/report.json',bounded=True,clearance=True,pressure_shaped=True)
        actuate(base/'pressure-transfer',execute=True,load_share=True,sigma=1.5,correct=True,
                settle_end=True,return_to_stance=False,end_equilibrium=False,terminal_effort=True)
    except (MissingSupportPolygon, MissingTerminalEquilibrium) as exc:
        report['rejection']=str(exc)
    else:
        report['native']=audit(base/(MODE+'-terminal-effort'))
    (base/'decision.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank', help='Screened DiP bank directory under the balance pilot')
    parser.add_argument('--check-start',action='store_true',help='Qualify the bounded, loaded starting pose before the moving trial')
    parser.add_argument('--rig-comparison',type=Path,help='Use rig files from a verified native comparison')
    args=parser.parse_args()
    bank=HERE/args.bank
    if (bank/'request.json').is_file():
        output=bank/'physics'
    elif args.bank in ('dip-dense-60','dip-dense-180'):
        output=HERE/('dip-physics' if args.bank=='dip-dense-60' else 'dip-physics-180')
    else:
        parser.error('Expected a typed request bank or a registered comparison bank')
    if args.check_start:
        output=output.with_name(output.name+'-checked-start')
    jobs=select(bank, output, args.rig_comparison)
    rows=[]
    if jobs:
        with ProcessPoolExecutor(max_workers=min(6,len(jobs))) as workers:
            rows=list(workers.map(partial(simulate,check_start=args.check_start),jobs))
    (output/'verification.json').write_text(json.dumps(rows,indent=2)+'\n')
