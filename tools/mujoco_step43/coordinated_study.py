#!/usr/bin/env python3
"""Step 43: independent arm start times on one continuous physical trajectory.

One inherited controller and integration loop. No splicing, state resets,
retuning, root supports, new mechanics, renderer or training.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCHEMA = 'dancemotion.bounded_coordinated_arm_experiment.v1'
RECIPES = {'bilateral': {'left': 0., 'right': 0.},
           'left_lead': {'left': 0., 'right': 2.},
           'right_lead': {'left': 2., 'right': 0.}}
TRIALS = (('symmetric_reference_1000hz', 'bilateral', .001, 12.),
          ('left_lead_1000hz', 'left_lead', .001, 14.),
          ('left_lead_2000hz', 'left_lead', .0005, 14.),
          ('right_lead_1000hz', 'right_lead', .001, 14.),
          ('right_lead_2000hz', 'right_lead', .0005, 14.))
REPLACEMENTS = {'tools/mujoco_step38/arm_reference.py',
                'tools/mujoco_step38/motion_measurements.py',
                'tools/mujoco_step42/asymmetric_study.py'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, 'Duplicate JSON key: '+k)
            result[k] = v
        return result
    def bad(value):
        raise ValueError('Nonfinite JSON constant: '+value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def ordinary(root, relative):
    p = Path(relative)
    require(not p.is_absolute() and p.parts and '..' not in p.parts,
            'Expected project-relative path')
    q = Path(root)
    require(not q.is_symlink(), 'Symlink project root refused')
    for part in p.parts:
        q /= part
        require(not q.is_symlink(), 'Symlink refused: '+str(q))
    q.resolve().relative_to(Path(root).resolve())
    return q


def valid_name(name):
    require(isinstance(name, str) and name not in ('', '.', '..') and
            all(c.isascii() and (c.isalnum() or c in '_-.') for c in name),
            'Unsafe output name')
    return name


def package_check():
    raw = (HERE/'SHA256SUMS.json').read_bytes()
    manifest = strict_json(raw)
    require(manifest['schema'] == 'dancemotion.package_hashes.v1', 'Wrong package manifest')
    expected = manifest['files']
    actual = {p.relative_to(HERE).as_posix() for p in HERE.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts
              and p.suffix in ('.py', '.json', '.sh', '.md')
              and p.name != 'SHA256SUMS.json'}
    require(actual == set(expected), 'Package coverage differs from manifest')
    snapshots = {str(HERE/'SHA256SUMS.json'): raw}
    for rel, sha in expected.items():
        p = ordinary(HERE, rel)
        b = p.read_bytes()
        require(digest(b) == sha, 'Package file changed: '+rel)
        snapshots[str(p)] = b
    return snapshots


def checkpoint(root, expected='after'):
    """Hash-bound accepted Step 42 plus a three-file, explicit source transition."""
    require(expected in ('before', 'after'), 'Unknown installation state')
    snapshots = package_check()
    def read(rel):
        p = ordinary(root, rel)
        raw = p.read_bytes()
        snapshots[str(p)] = raw
        return raw
    manifest = strict_json((HERE/'schedule_manifest.json').read_bytes())
    transitions = manifest['files']
    require(set(transitions) == REPLACEMENTS, 'Unexpected transition scope')
    raw = read('data/mujoco_step42/report.json')
    require(digest(raw) == manifest['accepted_step42_report_sha256'], 'Different Step 42 checkpoint')
    report = strict_json(raw)
    require(report.get('status') == 'MOVING_TARGET_EXPERIMENT_COMPLETE' and
            report.get('experiment_status') == 'ASYMMETRIC_ARM_EXPERIMENT_COMPLETE' and
            report.get('motion_status') == 'BOUNDED_ASYMMETRIC_ARM_MOTION_ESTABLISHED' and
            report.get('actuation_status') == 'MUJOCO_ACTUATION_VERIFIED' and
            report.get('inputs_unchanged') is True and report.get('outcome', {}).get('passed') is True,
            'Need the accepted Step 42 result')
    require(report['selected_response'] == 'tau5ms', 'Contact selection changed')
    for rel, sha in report['input_sha256'].items():
        b = read(rel)
        if rel in transitions:
            item = transitions[rel]
            require(sha == item['before_sha256'], 'Source ancestor changed: '+rel)
            sha = item[expected+'_sha256']
        require(digest(b) == sha, 'Accepted checkpoint file changed: '+rel)
    require(report['model_file'] == 'actuated_model.xml', 'Unexpected model filename')
    xml = read('data/mujoco_step42/actuated_model.xml')
    require(digest(xml) == report['model_sha256'] == manifest['model_sha256'], 'Accepted physical model changed')
    baseline = [t for t in report['trials'] if t['label'] == 'symmetric_reference_1000hz']
    require(len(baseline) == 1 and baseline[0]['completed'] and baseline[0]['motion_verdict']['passed'],
            'Missing accepted symmetric baseline')
    baseline = baseline[0]
    valid_name(baseline['canonical_file'])
    canonical = read('data/mujoco_step42/'+baseline['canonical_file'])
    require(digest(canonical) == baseline['canonical_sha256'], 'Baseline recording changed')
    return report, baseline, canonical, xml, snapshots


def bind_shared(root):
    base = root/'tools/mujoco_step42'
    old = sys.modules.get('asymmetric_study')
    require(old is None or Path(old.__file__).resolve() == base/'asymmetric_study.py',
            'Conflicting comparison module')
    sys.path.insert(0, str(base))
    previous = importlib.import_module('asymmetric_study')
    return previous, previous.bind_shared(root)


def plan_record(control_criteria, ref, metrics):
    specs = {name: ref.specification(start_offsets_s=offsets) for name, offsets in RECIPES.items()}
    return {'schema': SCHEMA, 'selected_response': 'tau5ms', 'references': specs,
            'trial_plan': [{'label':label, 'reference':name, 'timestep_s':dt, 'duration_s':duration}
                           for label,name,dt,duration in TRIALS],
            'maximum_integration_steps': sum(round(duration/dt) for _,_,dt,duration in TRIALS),
            'criteria': {name:metrics.criteria_record(control_criteria, spec) for name,spec in specs.items()},
            'coordinated_phase_criteria': {
                'per_joint_phase_rms_max_deg':metrics.NOMINAL_LIMITS['joint_rms_error_max_deg'],
                'windows':'All declared knot intervals after the first 0.5 s, including stationary and overlap intervals',
                'coverage':'Every selected joint in every phase; missing/partial phases cannot pass',
                'meaning':'Additional per-phase tracking gate, not a relaxation of existing limits'},
            'baseline_reproduction': {'position_tolerance_m':1e-4, 'orientation_tolerance_deg':.001,
                                     'gap_tolerance_m':5e-5, 'tracking_metric_tolerance_deg':.001},
            'success':'All four independent lead/timestep trials pass, including every phase; no averaging or dropped trials',
            'one_continuous_trajectory_per_trial':True,
            'controller_changed':False, 'mechanics_changed':False, 'integrator_changed':False,
            'curve_amplitudes_and_speed_bounds_changed':False, 'automatic_retuning':False,
            'between_phase_state_resets':False, 'failed_physical_outcomes_retained':True}


def phase_verdict(summary, measurements, spec, metrics):
    """Supplement the inherited whole-motion gates with per-phase tracking.

    An incomplete physical trial is a failed outcome, not a malformed trace.
    Missing or corrupt measurement fields are an execution-integrity error.
    """
    phases = measurements['phase_tracking']
    windows = spec['phase_windows_s']
    tracked = set(spec['moving_joints']) | set(spec['held_arm_joints'])
    require(isinstance(phases, list) and len(phases) == len(windows), 'Phase coverage differs from schedule')
    limit = metrics.NOMINAL_LIMITS['joint_rms_error_max_deg']
    dt = summary['timestep_s']
    require(isinstance(dt,(int,float)) and not isinstance(dt,bool) and math.isfinite(dt) and dt > 0., 'Invalid trace timestep')
    end = summary['duration_s']
    require(math.isfinite(end) and end >= 0., 'Invalid recorded duration')
    rows = []
    for phase, window in zip(phases, windows):
        require(phase['window_s'] == window and set(phase['per_joint_rms_deg']) == tracked,
                'Phase windows or joint coverage changed')
        n = phase['samples']
        require(isinstance(n, int) and not isinstance(n, bool) and n >= 0, 'Invalid phase sample count')
        a,b = window
        first = math.ceil((a-1e-9)/dt)
        last = min(summary['integration_steps'], math.floor((b+1e-9)/dt))
        expected_recorded = max(0, last-first+1)
        required_full = max(0, math.floor((b+1e-9)/dt)-first+1)
        require(n == expected_recorded, 'Phase sample count differs from actual trace clock')
        values = phase['per_joint_rms_deg']
        require(all((v is None and n==0) or (n>0 and isinstance(v,(int,float)) and not isinstance(v,bool)
                    and math.isfinite(v) and v>=0.) for v in values.values()), 'Invalid phase tracking error')
        coverage = n == required_full and end >= b-1e-8
        bad = [j for j,v in values.items() if v is None or v>limit]
        rows.append({'window_s':list(window), 'samples':n, 'required_samples':required_full,
                     'complete':coverage, 'passed':coverage and not bad, 'failed_joints':bad,
                     'maximum_joint_rms_deg':max(values.values()) if n else None})
    passed = all(row['passed'] for row in rows)
    return {'passed':passed, 'limit_deg':limit, 'phases':rows,
            'meaning':'Every scheduled transition/hold tracks at the existing 5-degree per-joint RMS bound; not general coordination'}


def coordinated_verdict(summary, measurements, independent, spec, metrics):
    result = copy.deepcopy(metrics.moving_verdict(summary, measurements, independent, spec))
    phase = phase_verdict(summary, measurements, spec, metrics)
    result['checks']['every_scheduled_phase_tracks'] = phase['passed']
    result['passed'] = all(result['checks'].values())
    result['failed_checks'] = [k for k,v in result['checks'].items() if not v]
    result['status'] = 'BOUNDED_ARM_MOTION_ESTABLISHED' if result['passed'] else 'ARM_MOTION_NOT_ESTABLISHED'
    result['meaning'] = 'One continuous independently timed arm reference on the unchanged engineering mannequin; not general dance or balance'
    return result, phase


def overall_outcome(trials):
    by = {t['label']:t for t in trials}
    require(len(by) == len(trials) and set(by) == {t[0] for t in TRIALS}, 'Missing/duplicate planned trial')
    require(by['symmetric_reference_1000hz']['motion_verdict']['passed'], 'Baseline did not pass')
    leads = {lead:all(by[f'{lead}_{hz}hz']['motion_verdict']['passed'] for hz in (1000,2000))
             for lead in ('left_lead','right_lead')}
    passed = all(leads.values())
    return {'status':'BOUNDED_COORDINATED_ARM_MOTION_ESTABLISHED' if passed else 'COORDINATED_ARM_MOTION_NOT_ESTABLISHED',
            'passed':passed, 'lead_passes':leads,
            'failed_trials':[t['label'] for t in trials if t['label']!='symmetric_reference_1000hz' and not t['motion_verdict']['passed']],
            'meaning':'Only these two 14-second arm schedules and timesteps; not arbitrary choreography or long-term balance'}


def reference_geometry(neutral, rig, profile, pp, geoms, upper, surface, policy, ref, previous):
    result = {name:ref.reference_geometry(neutral, rig, profile, pp, geoms, upper, surface,
                                        policy, start_offsets_s=offsets) for name,offsets in RECIPES.items()}
    maximum = angle = 0.
    for i in range(1401):
        t = i/100.
        left = ref.person_at(neutral, t, start_offsets_s=RECIPES['left_lead'])
        right = ref.person_at(neutral, t, start_offsets_s=RECIPES['right_lead'])
        m,a,_,_ = previous.compare_pose(rig, left, right, True)
        maximum = max(maximum,m); angle = max(angle,a)
    require(maximum<=1e-12 and angle<=1e-8, 'Lead-order references are not geometric mirrors')
    result['reflection'] = {'status':'REFERENCE_REFLECTION_VERIFIED', 'samples':1401,
                            'maximum_joint_position_difference_m':maximum,
                            'maximum_orientation_difference_deg':angle,
                            'scope':'Desired poses only; each physical trial runs independently'}
    return result


def run(args):
    start = time.monotonic(); root = Path(args.project).resolve(); valid_name(args.output_name)
    out = ordinary(root, 'data/'+args.output_name)
    require(not out.exists(), 'Output exists; preserve it and use a fresh output name')
    print('STEP43_BIND_ACCEPTED_ASYMMETRIC_CHECKPOINT', flush=True)
    accepted,baseline,baseline_raw,xml_raw,snapshots = checkpoint(root)
    previous, shared = bind_shared(root)
    ref,metrics,response,q37,context,prior,selected,policy,selected_xml,original_xml,more = shared
    snapshots.update(more)
    exp,control,observer_mod,bridge,rig,pp,ground,clip,receipt,base_xml,profile,geoms,mass,_,upper,surface = context
    require(xml_raw == selected_xml.encode(), 'Selected physical model differs')
    require(control.channels_for(profile) == accepted['controller_channels'], 'Gains/torque bounds changed')
    require(control.CRITERIA == prior['plan']['controller_criteria'], 'Holding criteria changed')
    require(q37.build_policy(rig,profile,geoms,surface.body_capsules(rig),pp.proxy_world_points) == policy,
            'Collision policy differs from the accepted geometry')
    response.verify_xml_delta(original_xml, xml_raw.decode(), policy, .005)
    old_rows = previous.canonical_rows(baseline_raw, baseline, rig)
    plan = plan_record(control.CRITERIA, ref, metrics)
    bridge.ensure_unchanged(snapshots); out.mkdir()
    try:
        bridge.save_json_new(out/'plan.json', plan)
        bridge.write_new(out/'actuated_model.xml', xml_raw)
        bridge.save_json_new(out/'collision_policy.json', policy)
        import mujoco as mj
        import numpy as np
        exp.check_version(mj, bridge)
        base = mj.MjModel.from_xml_string(base_xml)
        old_model = mj.MjModel.from_xml_string(original_xml)
        model = mj.MjModel.from_xml_string(xml_raw.decode())
        response.verify_native(mj,np,model,old_model,.005)
        mapping = ground.bind_physical(mj,base,rig,profile,geoms,bridge)
        channels = control.channels_for(profile)
        bindings,free = exp.bind_actuators(mj,np,model,base,rig,profile,mapping,channels)
        print('STEP43_MODEL_BOUND same_xml same_gains same_integrator free_root=6', flush=True)
        native = exp.native_actuator_probe(mj,np,model,base,mapping,bindings,free,
                                          rig,profile,geoms,clip,pp,ground,bridge,channels)
        bridge.save_json_new(out/'actuation_report.json', native)
        nominal = copy.deepcopy(clip['frames'][0]['people'][0]); nominal['id'] = 'physics_dancer_001'
        nominal['root_position'][:2] = [0.,0.]
        nominal['root_position'][2] += .001-pp.proxy_minimum_z(geoms,*rig.forward(nominal['local_rotations'],nominal['root_position']))
        geometry = reference_geometry(nominal,rig,profile,pp,geoms,upper,surface,policy,ref,previous)
        bridge.save_json_new(out/'target_geometry.json',geometry)
        print('STEP43_REFERENCE_GEOMETRY_AND_MIRROR_VERIFIED',flush=True)
        trials = []; rows_by = {}; reproduction = None
        for label,recipe,dt,duration in TRIALS:
            trial_model = mj.MjModel.from_xml_string(xml_raw.decode())
            response.verify_native(mj,np,trial_model,old_model,.005)
            tb,tf = exp.bind_actuators(mj,np,trial_model,base,rig,profile,mapping,channels)
            trial_model.opt.timestep = dt
            observer = observer_mod.ContactObserver(mj,np,trial_model,
                        int(mj.mj_name2id(trial_model,mj.mjtObj.mjOBJ_GEOM,'floor')),policy['enabled_pairs'])
            reference = ref.ArmReference(rig,profile,mapping,pp,trial_model.nq,nominal,
                                        start_offsets_s=RECIPES[recipe])
            spec = reference.specification()
            require(spec['duration_s']==duration, 'Trial clock differs from reference schedule')
            print(f'STEP43_RUN {label} offsets={RECIPES[recipe]} continuous_duration={duration:g}s',flush=True)
            # Exactly one call for the entire phrase, never one call per phase.
            trial = exp.run_trial(mj,np,trial_model,mapping,rig,profile,pp,ground,bridge,tb,tf,nominal,
                                  reference,label,duration,True,out,check_fall=True,contact_observer=observer)
            trial['reference'] = spec
            trial['independent_clearance'] = q37.audit_canonical(out,trial,rig,upper,surface,policy,bridge)
            trial['motion_metrics'] = metrics.analyze_recording(mj,np,trial_model,out,trial,reference,tb,mapping,bridge)
            if recipe == 'bilateral':
                trial['motion_verdict'] = metrics.moving_verdict(trial,trial['motion_metrics'],trial['independent_clearance'],spec)
            else:
                trial['motion_verdict'],trial['phase_verdict'] = coordinated_verdict(
                    trial,trial['motion_metrics'],trial['independent_clearance'],spec,metrics)
            rows_by[label] = previous.canonical_rows((out/trial['canonical_file']).read_bytes(),trial,rig)
            roots = [row['person']['root_position'] for row in rows_by[label]]
            trial['sampled_root_motion'] = {'canonical_samples':len(roots),
                'lateral_x_displacement_range_m':[min(p[0]-roots[0][0] for p in roots),max(p[0]-roots[0][0] for p in roots)],
                'maximum_abs_lateral_x_displacement_m':max(abs(p[0]-roots[0][0]) for p in roots),
                'meaning':'Saved-sample pelvis motion, not a separate success gate'}
            trials.append(trial)
            bridge.save_json_new(out/(label+'_evaluation.json'),trial)
            print('STEP43_RECORDED',label,trial['motion_verdict']['status'],
                  'failed='+','.join(trial['motion_verdict']['failed_checks']),flush=True)
            if recipe == 'bilateral':
                reproduction = previous.compare_baseline(baseline,trial,old_rows,rows_by[label],rig)
                bridge.save_json_new(out/'baseline_reproduction.json',reproduction)
                require(reproduction['passed'], 'Symmetric baseline not reproduced; stop before coordination')
                print('STEP43_SYMMETRIC_BASELINE_REPRODUCED',flush=True)
        comparisons = {}
        by = {t['label']:t for t in trials}
        for hz in (1000,2000):
            key = f'left_vs_mirrored_right_lead_{hz}hz'
            labels = (f'left_lead_{hz}hz',f'right_lead_{hz}hz')
            comparisons[key] = previous.compare_trajectories(rig,rows_by[labels[0]],rows_by[labels[1]],True)
            comparisons[key]['both_trials_completed'] = all(by[n]['completed'] for n in labels)
            comparisons[key]['covers_full_declared_schedule'] = comparisons[key]['both_trials_completed'] and comparisons[key]['common_samples']==1401
        for lead in ('left_lead','right_lead'):
            labels = (lead+'_1000hz',lead+'_2000hz')
            comparisons[lead+'_timestep_comparison'] = previous.compare_trajectories(rig,rows_by[labels[0]],rows_by[labels[1]])
            comparisons[lead+'_timestep_comparison']['both_trials_completed'] = all(by[n]['completed'] for n in labels)
            comparisons[lead+'_timestep_comparison']['covers_full_declared_schedule'] = comparisons[lead+'_timestep_comparison']['both_trials_completed'] and comparisons[lead+'_timestep_comparison']['common_samples']==1401
        bridge.save_json_new(out/'trajectory_comparisons.json',comparisons)
        response.verify_recorded_outputs(bridge,out,trials)
        bridge.ensure_unchanged(snapshots)
        outcome = overall_outcome(trials)
        result = {'schema':SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE',
            'experiment_status':'CONTINUOUS_ARM_COORDINATION_EXPERIMENT_COMPLETE',
            'actuation_status':native['status'],'motion_status':outcome['status'],'outcome':outcome,
            'mujoco_version':mj.__version__,'model_file':'actuated_model.xml','model_sha256':digest(xml_raw),
            'selected_response':'tau5ms','controller':control.PROFILE,'controller_channels':channels,
            'plan':plan,'baseline_reproduction':reproduction,'reference_geometry':geometry,
            'trials':trials,'trajectory_comparisons':comparisons,
            'simulation_steps':sum(t['integration_steps'] for t in trials),'inputs_unchanged':True,
            'input_sha256':{str(Path(p).relative_to(root)) if Path(p).is_relative_to(root) else Path(p).name:digest(b)
                            for p,b in snapshots.items()},
            'elapsed_seconds':time.monotonic()-start,'limitations':limitations()}
        bridge.save_json_new(out/'report.json',result)
        print('CONTINUOUS_ARM_COORDINATION_EXPERIMENT_COMPLETE',flush=True)
        print(outcome['status'],flush=True)
        print('Lead passes:',outcome['lead_passes'],flush=True)
        print('Report:',out/'report.json',flush=True)
        return result
    except BaseException as error:
        try:
            bridge.save_json_new(out/'failure.json',{'status':'CONTINUOUS_COORDINATION_EXECUTION_FAILED',
                'error_type':type(error).__name__,'error':str(error),'partial_outputs_preserved':True})
        except Exception:
            pass
        raise


def limitations():
    return ['Two lead orders of one 14-second arm schedule; not arbitrary choreography or long-term balance.',
            'Each arm reuses the same 20-degree shoulder/30-degree elbow curve at original speed; only its start time differs.',
            'The simulation is continuous across the arm phases. Different timestep/lead trials have separate initializations.',
            'Same uncalibrated inertias, joint ranges, attachment exclusions, sole proxies and 5 ms soft self-contact.',
            'No controller/gain/torque-bound/integrator changes; no root motor, support, pose overwrite, velocity reset or hidden recovery.',
            'Target position only; no COM planner, desired-velocity/acceleration feedforward or learning.',
            'Native tracking/contact observations cover integration states; independent geometry uses 100 Hz saved samples.',
            'Two timesteps and mirrored diagnostics do not prove continuous-time clearance or convergence.',
            'Per-phase RMS gates supplement unchanged whole-motion limits; failures are not averaged away.',
            'No Blender export, camera capture, appearance changes, multi-person simulation or training in this step.']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default='.')
    parser.add_argument('--output-name',default='mujoco_step43')
    try:
        run(parser.parse_args())
    except Exception as error:
        print('STEP43_STOP:',error,file=sys.stderr,flush=True)
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == '__main__':
    main()
