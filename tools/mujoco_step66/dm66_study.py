"""Execute the fixed Step66 pilot in the existing qualified MuJoCo environment."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import platform
import sys
import time
import traceback

sys.dont_write_bytecode = True
from dm66_common import *
import dm66_reference as reference_plans
from dm66_results import qualification, lineage, check_trial_artifacts


def run(root):
    started = time.monotonic()
    root = Path(root).resolve()
    require(HERE == root / PACKAGE, 'Run the installed Step66 package inside its project')
    expected = source_hashes(True)
    package_files = package_check()
    verify_files(root, expected)
    from dm66_install import current
    require(current(root)[1], 'The shared execution migration is not installed')
    prior = read(root, PRIOR_REPORT)
    plan = experiment_plan(prior)
    out = safe(root, WORK)
    require(out.is_dir() and read(root, WORK + '/plan.json') == plan, 'Runner-owned frozen plan required')
    require(not (out / 'report.json').exists() and not (out / 'native_started.json').exists(),
            'Native attempt already exists; preserve outputs')
    publish(out / 'native_started.json', {'schema': SCHEMA, 'status': 'NATIVE_ATTEMPT_STARTED',
                                        'declared_maximum_integration_steps': plan['maximum_integration_steps']})
    trials, active, r = [], None, None
    try:
        print('STEP66_BIND_ACCEPTED_PHYSICS', flush=True)
        old_checkpoint = bind_module(root, 'tools/mujoco_step50', 'whole_checkpoint')
        r = old_checkpoint.bind_runtime(root)
        for path, raw in r.snap.items():
            relative = Path(path).relative_to(root).as_posix()
            require(relative in expected and digest(raw) == expected[relative],
                    'Low-level binding source differs: ' + relative)
        study = bind_module(root, 'tools/mujoco_step50', 'whole_study')
        episode = bind_module(root, 'src', 'support_aware_episode')
        original_package_snapshot = old_checkpoint.package_check()
        baseline = baseline_records(root, prior)
        require(r.control.channels_for(r.profile) == prior['controller_channels'], 'Motor routing/limits changed')
        require(r.bm.PROFILE == plan['controller'] and r.bm.SOLVER == plan['numerical_solver'],
                'Accepted policy or numerical solver changed')
        require(r.mm.NOMINAL_LIMITS == plan['original_joint_contact_limits']
                and r.lm.LIMITS == plan['lower_body_limits'], 'Accepted measurement limits changed')
        policy = read(root, 'data/mujoco_step37/collision_policy.json')
        require(r.q37.build_policy(r.rig, r.profile, r.geoms,
                                  r.surface.body_capsules(r.rig), r.pp.proxy_world_points) == policy,
                'Accepted collision graph changed')
        xml = safe(root, MODEL).read_bytes()
        require(digest(xml) == prior['model_sha256'], 'Accepted model differs')
        shift = plan['com_reference_ground_alignment_z_m']
        captured = r.qualifier.qualify()
        publish(out / 'captured_optimizer_regression.json', captured)
        publish(out / 'actuated_model.xml', xml)
        import mujoco as mj
        import numpy as np
        r.exp.check_version(mj, r.bridge)
        base = mj.MjModel.from_xml_string(r.base_xml)
        model = mj.MjModel.from_xml_string(xml.decode())
        mapping = r.ground.bind_physical(mj, base, r.rig, r.profile, r.geoms, r.bridge)
        channels = r.control.channels_for(r.profile)
        bindings, free = r.exp.bind_actuators(mj, np, model, base, r.rig, r.profile, mapping, channels)
        require(free == list(range(6)) and mapping[r.rig.root]['qpos_address'] == 0,
                'Accepted free-root layout changed')
        actuation = r.exp.native_actuator_probe(mj, np, model, base, mapping, bindings, free,
                    r.rig, r.profile, r.geoms, r.clip, r.pp, r.ground, r.bridge, channels)
        publish(out / 'actuation_report.json', actuation)

        # This is the original declared initial pose placement, before integration.
        initial = copy.deepcopy(r.clip['frames'][0]['people'][0])
        initial['id'] = 'physics_dancer_001'
        initial['root_position'][:2] = [0., 0.]
        initial['root_position'][2] += .001 - r.pp.proxy_minimum_z(
            r.geoms, *r.rig.forward(initial['local_rotations'], initial['root_position']))
        refs = reference_plans.bind_all(r, mapping, model.nq, initial, prior)
        reference_audit = reference_plans.audit_bound_references(r, refs, prior)
        geometry = {name: r.jt.geometry(ref, r.geoms, r.upper, r.surface, policy)
                    for name, ref in refs.items()}
        geometry['reference_invariants'] = reference_audit
        geometry['relative_measurements'] = {name: r.tm.relative_probe(ref) for name, ref in refs.items()}
        old_geometry = read(root, 'data/mujoco_step50/target_geometry.json')
        require(geometry['regression_left'] == old_geometry['whole_left'],
                'Accepted regression target geometry changed')
        require(all(probe == old_geometry['relative_measurements']['whole_left']
                    for probe in geometry['relative_measurements'].values()), 'Accepted torso target changed')
        publish(out / 'target_geometry.json', geometry)
        print('STEP66_TARGET_GEOMETRY_VERIFIED references=3 native_steps=0', flush=True)
        relative = r.torso.native_relative_probe(mj, np, model, mapping, r.rig, r.profile, r.pp, initial)
        publish(out / 'relative_orientation_probe.json', relative)
        controls = r.native.probe(mj, model, mapping, r.rig, refs['regression_left'],
                                  bindings, free, r.sp.derivatives, shift)
        late = []
        for name, ref in refs.items():
            for timestamp in (0., 3., 5., 9., 13., 14.):
                q, velocity, acceleration = r.sp.derivatives(mj, np, model, ref, timestamp)
                scratch = mj.MjData(model)
                scratch.qpos[:] = q
                mj.mj_kinematics(model, scratch)
                person = ref.person_at(timestamp)
                r.bridge.compare_world(r.rig.forward(person['local_rotations'], person['root_position']),
                        r.bridge.read_world(scratch, mapping), 'Step66 declared reference clock/pose')
                require(float(scratch.time) == 0. and np.array_equal(scratch.qpos, q),
                        'Reference probe advanced or repaired state')
                late.append({'reference': name, 'time_s': timestamp,
                             'maximum_desired_velocity': float(np.max(np.abs(velocity))),
                             'maximum_desired_acceleration': float(np.max(np.abs(acceleration)))})
        controls['declared_clock_pose_checks'] = late
        publish(out / 'controller_native_probe.json', controls)
        loaded = check_loaded_sources(root, expected)
        verify_files(root, expected)
        require(package_check() == package_files, 'Step66 package changed during binding')

        for item in plan['trial_plan']:
            label = item['label']
            active = label
            if item['group'] == 'candidate':
                require(len(trials) >= 2 and all(t['prefix_reproduction']['passed'] for t in trials[:2]),
                        'Both accepted whole-left witnesses must reproduce before candidates')
            witness = baseline[item['baseline_label']] if item['baseline_label'] else None
            print(f'STEP66_RUN {label} duration={item["duration_s"]:g}s dt={item["timestep_s"]:g}', flush=True)
            trial = episode.run_episode(r, mj, np, model_xml=xml, base_model=base,
                    mapping=mapping, channels=channels, initial=initial, reference=refs[item['reference']],
                    label=label, duration_s=item['duration_s'], timestep_s=item['timestep_s'],
                    output_dir=out, collision_policy=policy,
                    com_reference_ground_alignment_z_m=shift,
                    combine_verdict=study.combine_verdict, baseline=witness)
            trial['group'] = item['group']
            check_trial_artifacts(out, trial)
            publish(out / (label + '_evaluation.json'), trial)
            trials.append(trial)
            active = None
            if witness is not None:
                print('STEP66_ACCEPTED_WHOLE_LEFT_REPRODUCED ' + label, flush=True)
            print('STEP66_RECORDED ' + label + ' ' + trial['motion_verdict']['status']
                  + ' failed=' + ','.join(trial['motion_verdict']['failed_checks']), flush=True)
        outcome = qualification(trials, plan, prior)
        sources = lineage(trials, plan, prior)
        publish(out / 'lineage.json', sources)
        verify_files(root, expected)
        require(package_check() == package_files, 'Step66 package changed during native execution')
        old_checkpoint.unchanged(original_package_snapshot)
        loaded = check_loaded_sources(root, expected)
        report = {
            'schema': SCHEMA,
            'status': 'MOTION_QUALIFICATION_PILOT_EXECUTION_COMPLETE',
            'motion_status': outcome['status'],
            'outcome': outcome,
            'plan': plan,
            'trials': trials,
            'model_file': 'actuated_model.xml',
            'model_sha256': digest(xml),
            'controller_channels': channels,
            'simulation_steps': sum(t['integration_steps'] for t in trials),
            'parent_report_sha256': expected[PRIOR_REPORT],
            'step65_visual_approval': read(HERE, 'evidence/step65_visual_approval.json'),
            'related_source_group': PARENT_GROUP,
            'split_assignment': 'unassigned',
            'inputs_unchanged': True,
            'input_sha256': expected,
            'package_sha256': package_files,
            'actually_imported_scientific_sources': loaded,
            'runtime': {'python': platform.python_version(), 'mujoco': mj.__version__,
                        'numpy': np.__version__, 'platform': platform.platform()},
            'mujoco_version': mj.__version__,
            'elapsed_seconds': time.monotonic() - started,
            'limitations': [
                'Two new desired arm compositions on one fixed-stance bend and torso schedule; no stepping, jumping, arbitrary choreography, or human biomechanics claim.',
                'Rate pairs and closely related compositions share one parent lineage and remain unassigned to dataset splits.',
                'The unchanged compliant contact model is not qualified for impact or human falls.',
                'Target geometry checks are sampled; actual physical measurements use the existing dense native scoring.',
                'No automatic approval as training data, learned perception, model training, or real-camera result.',
                'The extraction has controlled differential tests; this pilot adds native whole-left reproduction, not a full native rerun of all historical Step50 conditions.',
            ],
        }
        publish(out / 'report.json', report)
        print(report['status'], flush=True)
        print(outcome['status'], flush=True)
        return 0
    except BaseException as error:
        if r is not None and isinstance(error, r.solver.NumericalFailure) and error.arrays:
            try:
                import numpy as np
                with (out / 'rejected_problem.npz').open('xb') as stream:
                    np.savez_compressed(stream, **error.arrays)
                publish(out / 'optimizer_failure.json', {'error': str(error), 'details': error.details,
                        'current_trial': active, 'rejected_command_applied': False})
            except Exception as secondary:
                print('STEP66_OPTIMIZER_SIDECAR_ERROR ' + str(secondary), file=sys.stderr, flush=True)
        try:
            publish(out / 'native_failure.json', {
                'schema': SCHEMA, 'status': 'MOTION_QUALIFICATION_PILOT_EXECUTION_FAILED',
                'error_type': type(error).__name__, 'error': str(error),
                'traceback': traceback.format_exc(), 'current_trial': active,
                'finalized_trials': [t['label'] for t in trials],
                'finalized_trial_integration_steps': sum(t['integration_steps'] for t in trials),
                'active_trial_steps': 'Inspect retained partial native streams; no finalized count claimed.',
                'partial_outputs_preserved': True, 'automatic_retry': False,
            })
        except Exception as secondary:
            print('STEP66_NATIVE_FAILURE_SIDECAR_ERROR ' + str(secondary), file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    try:
        raise SystemExit(run(parser.parse_args().project))
    except (Exception, KeyboardInterrupt) as error:
        print('STEP66_NATIVE_STOP ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)
