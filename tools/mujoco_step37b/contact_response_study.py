#!/usr/bin/env python3
"""Step 37B: bounded self-contact response study; no existing file is edited.

Reuse the installed Step 36 integrator/controller and Step 37 contact observer,
policy, and independent capsule audit. Keep all physical acceptance budgets.
Change one *normal contact-law parameter* uniformly, never one selected pair.
No automatic model promotion. Physics results are produced only by a local run.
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
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
SCHEMA = 'dancemotion.self_contact_response_study.v1'
RECIPES = (('tau10ms', .010), ('tau5ms', .005), ('tau2p5ms', .0025))
TRIALS = (('passive_1000hz', .001, .68, False, 0.),
          ('passive_2000hz', .0005, .68, False, 0.),
          ('hold_1000hz', .001, 4., True, 0.),
          ('hold_2000hz', .0005, 4., True, 0.),
          ('tilt_forward_1000hz', .001, 4., True, -2.))
SELF_BUDGET_M = .005
# Separate reproducibility checks, not alternative contact acceptance tolerances.
BASELINE_GAP_REPRODUCTION_M = .00005
BASELINE_COM_REPRODUCTION_M = .0001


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
    require(not p.is_absolute() and p.parts and all(x not in ('.', '..') for x in p.parts),
            'Expected a project-relative path')
    out = root
    for part in p.parts:
        out = out/part
        require(not out.is_symlink(), 'Symlink input/output refused: '+str(out))
    out.resolve().relative_to(root.resolve())
    return out


def valid_name(name):
    require(isinstance(name, str) and name not in ('', '.', '..') and
            all(x.isascii() and (x.isalnum() or x in '_-.') for x in name), 'Unsafe output name')
    return name


def tree(node):
    return (node.tag, tuple(sorted(node.attrib.items())), (node.text or '').strip(),
            tuple(tree(child) for child in node))


def numbers(value, length):
    values = [float(x) for x in value.split()]
    require(len(values) == length and all(math.isfinite(x) for x in values), 'Invalid parameter vector')
    return values


def checked_pairs(xml, policy):
    root = ET.fromstring(xml)
    contact = root.find('contact')
    require(contact is not None and len(contact) == len(policy['enabled_pairs']) > 0,
            'Missing or changed explicit self-contact table')
    require(root.find('option').get('cone') == 'elliptic', 'Independent friction law needs elliptic cones')
    expected = policy['pair_settings']
    require(numbers(expected['solref'], 2) == [.01, 1.], 'Unexpected baseline self-contact law')
    for i, (node, pair) in enumerate(zip(contact, policy['enabled_pairs'])):
        want = dict(name=f'self_{i:04d}', geom1=pair[0], geom2=pair[1], **expected)
        require(node.tag == 'pair' and node.attrib == want and 'floor' not in pair,
                'Baseline contact pair changed: '+str(i))
    return root, contact


def response_xml(original, policy, normal_time_s):
    require(isinstance(normal_time_s, (int, float)) and not isinstance(normal_time_s, bool)
            and math.isfinite(normal_time_s) and normal_time_s in [t for _, t in RECIPES],
            'Use one of the three predeclared response times')
    root, pairs = checked_pairs(original, policy)
    for pair in pairs:
        # MuJoCo's default solreffriction="0 0" inherits normal solref. Make
        # its original effective value explicit so changing normal response
        # does NOT simultaneously change tangential frictional damping.
        pair.set('solreffriction', policy['pair_settings']['solref'])
        pair.set('solref', f'{normal_time_s:.10g} 1')
    ET.indent(root, space='  ')
    result = ET.tostring(root, encoding='unicode')+'\n'
    verify_xml_delta(original, result, policy, normal_time_s)
    return result


def verify_xml_delta(original, candidate, policy, tau):
    old, oldpairs = checked_pairs(original, policy)
    new = ET.fromstring(candidate)
    pairs = new.find('contact')
    require(pairs is not None and len(pairs) == len(oldpairs), 'Contact policy changed')
    for a, b in zip(oldpairs, pairs):
        require(b.tag == 'pair' and numbers(b.get('solref', ''), 2) == [tau, 1.]
                and numbers(b.get('solreffriction', ''), 2) == [.01, 1.], 'Wrong response recipe')
        b.attrib.pop('solreffriction')
        b.set('solref', a.get('solref'))
    require(tree(old) == tree(new), 'Candidate edited more than normal response / explicit original friction law')


def recipe_record(name, tau):
    return {'name': name, 'normal_solref': [tau, 1.], 'friction_solref': [.01, 1.],
            'uniform_for_every_enabled_self_pair': True,
            'floor_contact_law_unchanged': True, 'impedance_friction_geometry_unchanged': True}


def plan_record(prefix):
    valid_name(prefix)
    require(all(tau >= 2*dt for _, tau in RECIPES for _, dt, _, _, _ in TRIALS),
            'Declared response time is below two timesteps')
    return {'schema': SCHEMA, 'recipes': [recipe_record(n, t) for n, t in RECIPES],
            'trial_plan': [{'label': n, 'timestep_s': dt, 'duration_s': duration,
                            'powered': powered, 'initial_tilt_deg': angle}
                           for n, dt, duration, powered, angle in TRIALS],
            'self_penetration_budget_m': SELF_BUDGET_M,
            'baseline_gap_reproduction_m': BASELINE_GAP_REPRODUCTION_M,
            'baseline_final_com_reproduction_m': BASELINE_COM_REPRODUCTION_M,
            'output_names': [prefix+'_'+n for n, _ in RECIPES],
            'maximum_planned_integration_steps': sum(round(d/dt) for _, dt, d, _, _ in TRIALS)*len(RECIPES),
            'automatic_promotion': False,
            'selection': 'List all bounded passes; do not choose or install a model automatically.'}


def study_destinations(root, prefix):
    plan = plan_record(prefix)
    directories = [ordinary(root, 'data/'+prefix)]+[ordinary(root, 'data/'+n) for n in plan['output_names']]
    require(all(not p.exists() for p in directories),
            'Study output exists; preserve it and use a fresh --output-name')
    return directories


def load_receipt(root):
    """Check actual installed source against the latest uploaded run's receipt."""
    rp = ordinary(root, 'data/mujoco_step37/report.json')
    raw = rp.read_bytes(); report = strict_json(raw); snapshots = {str(rp): raw}
    require(report.get('experiment_status') == 'SELF_CONTACT_EXPERIMENT_COMPLETE'
            and report.get('actuation_status') == 'MUJOCO_ACTUATION_VERIFIED'
            and report.get('mujoco_version') == '3.14.0' and report.get('inputs_unchanged') is True,
            'A complete Step 37 receipt is required, not an interrupted run')
    require(report.get('standing_status') == 'BOUNDED_POSTURE_HOLD_ESTABLISHED',
            'Step 37 did not preserve the standing reference')
    require(report['criteria']['maximum_contact_penetration_m'] == SELF_BUDGET_M,
            'Do not change the acceptance budget')
    implementation = report['implementation_sha256']
    for required in ('tools/mujoco_step36/experiment.py', 'tools/mujoco_step36/posture_control.py',
                     'tools/mujoco_step36/contact_observations.py',
                     'tools/mujoco_step37/qualify_self_contact.py', 'tools/mujoco_step37/collision_policy.py'):
        require(required in implementation, 'Missing implementation receipt: '+required)
    for rel, sha in implementation.items():
        path = ordinary(root, rel); data = path.read_bytes()
        require(digest(data) == sha, 'Installed source differs from Step 37: '+rel)
        snapshots[str(path)] = data
    require(report['model_file'] == 'actuated_model.xml', 'Unexpected model name')
    mp = ordinary(root, 'data/mujoco_step37/actuated_model.xml'); model = mp.read_bytes()
    require(digest(model) == report['model_sha256'], 'Recorded Step 37 model changed')
    snapshots[str(mp)] = model
    cp = ordinary(root, 'data/mujoco_step37/collision_policy.json'); craw = cp.read_bytes()
    policy = strict_json(craw); snapshots[str(cp)] = craw
    checked_pairs(model.decode(), policy)
    require(len(policy['enabled_pairs']) == 609 and len(policy['excluded_pairs']) == 57,
            'Expected the accepted 609/57 structural policy')
    for rel, key in (('data/mujoco_step36_fixed/report.json', 'prior_report_sha256'),
                     ('data/step36_arm_clearance_audit.json', 'prior_audit_sha256')):
        p = ordinary(root, rel); b = p.read_bytes()
        require(digest(b) == report[key], 'Step 37 provenance link changed: '+rel)
        snapshots[str(p)] = b
    require(len({t['label'] for t in report['trials']}) == len(report['trials']), 'Duplicate trial names')
    return report, policy, model.decode(), snapshots


def bind(root, snapshots):
    directory = root/'tools/mujoco_step37'
    for name in ('qualify_self_contact', 'collision_policy'):
        previous = sys.modules.get(name)
        require(previous is None or Path(previous.__file__).resolve() == directory/(name+'.py'),
                'Conflicting imported module: '+name)
    sys.path.insert(0, str(directory))
    q37 = importlib.import_module('qualify_self_contact')
    context = q37.bind_project(root)
    snapshots.update(context[13])
    return q37, context


def verify_native(mj, np, candidate, reference, tau):
    """Native invariants supplement, not replace, the complete XML diff."""
    require(candidate.npair == reference.npair == 609, 'Compiled pair count differs')
    for attr in ('pair_geom1', 'pair_geom2', 'pair_dim', 'pair_friction', 'pair_solimp',
                 'pair_margin', 'pair_gap', 'geom_solref', 'geom_solimp', 'geom_friction',
                 'geom_contype', 'geom_conaffinity'):
        require(np.array_equal(getattr(candidate, attr), getattr(reference, attr)), 'Compiled contact invariant: '+attr)
    require(np.all(np.abs(candidate.pair_solref - np.asarray([tau, 1.])) < 1e-14), 'Compiled normal solref differs')
    require(np.all(np.abs(candidate.pair_solreffriction - np.asarray([.01, 1.])) < 1e-14),
            'Compiled tangential solref differs')
    effective = np.where(np.all(reference.pair_solreffriction == 0, axis=1)[:, None],
                         reference.pair_solref, reference.pair_solreffriction)
    require(np.all(np.abs(effective-candidate.pair_solreffriction) < 1e-14), 'Effective friction law changed')
    require(not int(candidate.opt.disableflags) & int(mj.mjtDisableBit.mjDSBL_REFSAFE), 'Reference-safety clamp disabled')
    require(not int(candidate.opt.enableflags) & int(mj.mjtEnableBit.mjENBL_OVERRIDE), 'Global contact override enabled')
    return {'normal_solref': [tau, 1.], 'friction_solref': [.01, 1.],
            'pairs_checked': int(candidate.npair), 'all_other_pair_fields_equal': True,
            'floor_geom_parameters_equal': True, 'refsafe_enabled': True, 'contact_override_disabled': True}


def baseline_reproduction(prior, trials):
    old = {t['label']: t for t in prior['trials']}
    result = {}
    for t in trials:
        p = old[t['label']]
        error = abs(t['self_contact_observations']['minimum_gap_capped_m']-
                    p['self_contact_observations']['minimum_gap_capped_m'])
        com = math.dist(t['final_com_m'], p['final_com_m'])
        same_verdict = (t['posture_hold']['passed'] if t['posture_hold'] else None) == \
                       (p['posture_hold']['passed'] if p['posture_hold'] else None)
        passed = (t['completed'] == p['completed'] and same_verdict
                  and error <= BASELINE_GAP_REPRODUCTION_M and com <= BASELINE_COM_REPRODUCTION_M)
        result[t['label']] = {'minimum_gap_difference_m': error, 'final_com_difference_m': com,
                            'same_behavioral_verdict': same_verdict, 'passed': passed}
    return {'passed': all(r['passed'] for r in result.values()) and len(result) == 5, 'trials': result,
            'meaning': 'Rerun with original normal response and explicitly equivalent friction response.'}


def bounded_outcome(q37, prior, trials):
    off = next(t for t in prior['trials'] if t['label'] == 'no_selfcontact_1000hz')
    require(q37.SELF_BUDGET_M == SELF_BUDGET_M, 'Installed qualification budget changed')
    # Prior no-self-contact evidence is referenced, not falsely reported as rerun.
    result = q37.qualification_outcome([off]+trials)
    result['negative_control'] = {'source': 'data/mujoco_step37/report.json',
                                  'label': off['label'], 'rerun_in_this_study': False}
    return result


def small_summary(report):
    return {'recipe': report['response_recipe'], 'status': report['self_contact_status'],
            'qualification': report['qualification'], 'model_sha256': report['model_sha256'],
            'trials': [{'label': t['label'], 'completed': t['completed'],
                        'minimum_self_gap_m': t['self_contact_observations']['minimum_gap_capped_m'],
                        'worst_pair': t['self_contact_observations']['worst_pair'],
                        'worst_time_s': t['self_contact_observations']['worst_time_s'],
                        'peak_self_normal_force_N': t['self_contact_observations']['peak_self_normal_force_N'],
                        'first_self_reaction_s': t['self_contact_observations']['first_positive_force_time_s'],
                        'self_contact_samples': t['self_contact_observations']['active_self_contact_samples'],
                        'minimum_floor_contact_distance_m': t['minimum_contact_distance_m'],
                        'peak_floor_vertical_force_N': t['peak_floor_vertical_force_N'],
                        'maximum_joint_limit_excess_deg': t['maximum_limit_excess_deg'],
                        'final_com_m': t['final_com_m'], 'hold': t['posture_hold'],
                        'independent_clearance': t['independent_clearance']}
                       for t in report['trials']]}


def verify_recorded_outputs(bridge, out, trials):
    for t in trials:
        for f, h in (('trace_file', 'trace_sha256'), ('canonical_file', 'canonical_sha256')):
            path = out/t[f]
            require(path.parent == out and path.name == t[f] and not path.is_symlink(), 'Unsafe recorded output path')
            require(bridge.digest(path.read_bytes()) == t[h], 'A recorded output changed: '+t[f])


def run(args):
    started = time.monotonic(); root = Path(args.project).resolve()
    plan = plan_record(args.output_name)
    print('STEP37B_CHECK_EXISTING_RECEIPTS', flush=True)
    prior, policy, original_xml, snapshots = load_receipt(root)
    for p in Path(__file__).resolve().parent.glob('*.py'):
        snapshots[str(p)] = p.read_bytes()
    q37, context = bind(root, snapshots)
    exp, control, observer_mod, bridge, rig, pp, ground, clip, receipt, base_xml, profile, geoms, mass, _, upper, surface = context
    require(control.CRITERIA == prior['criteria'] and control.channels_for(profile) == prior['controller_channels'],
            'Controller or criteria changed')
    actual_policy = q37.build_policy(rig, profile, geoms, surface.body_capsules(rig), pp.proxy_world_points)
    require(actual_policy == policy, 'Policy no longer matches canonical physical geometry')
    old_xml = control.make_actuated_xml(base_xml, control.channels_for(profile))
    require(q37.add_contacts(old_xml, policy) == original_xml, 'Step 37 model differs from the inspected generator')
    directories = study_destinations(root, args.output_name)
    out = directories[0]
    import mujoco as mj
    import numpy as np
    exp.check_version(mj, bridge)
    base = mj.MjModel.from_xml_string(base_xml)
    reference = mj.MjModel.from_xml_string(original_xml)
    ground_model = mj.MjModel.from_xml_string(old_xml)
    mapping = ground.bind_physical(mj, base, rig, profile, geoms, bridge)
    q37.verify_compiled_policy(mj, np, reference, ground_model, policy)
    channels = control.channels_for(profile)
    bridge.ensure_unchanged(snapshots)
    # Reserve every destination before the experiment; none is an existing run.
    out.mkdir()
    current = out
    try:
        for p in directories[1:]: p.mkdir()
        plan['controller_criteria'] = copy.deepcopy(control.CRITERIA)
        plan['prior_report_sha256'] = digest(snapshots[str(root/'data/mujoco_step37/report.json')])
        bridge.save_json_new(out/'plan.json', plan)
        nominal = copy.deepcopy(clip['frames'][0]['people'][0]); nominal['id'] = 'physics_dancer_001'
        nominal['root_position'][:2] = [0., 0.]
        nominal['root_position'][2] += .001-pp.proxy_minimum_z(geoms, *rig.forward(nominal['local_rotations'], nominal['root_position']))
        target = np.asarray(pp.encode_qpos(rig, nominal, mapping, profile, reference.nq))
        reports = []; reproduction = None
        for (name, tau), folder in zip(RECIPES, directories[1:]):
            current = folder
            xml = response_xml(original_xml, policy, tau)
            bridge.write_new(folder/'actuated_model.xml', xml.encode())
            bridge.save_json_new(folder/'response_recipe.json', recipe_record(name, tau))
            trials = []; native_checks = []
            for label, dt, duration, powered, angle in TRIALS:
                print(f'STEP37B_RESPONSE {name} trial={label} normal_time={tau:g}s dt={dt:g}s', flush=True)
                model = mj.MjModel.from_xml_string(xml)
                checked = verify_native(mj, np, model, reference, tau)
                bindings, free = exp.bind_actuators(mj, np, model, base, rig, profile, mapping, channels)
                # Run the original enabled/disabled/re-enabled native telemetry probe.
                if not native_checks:
                    checked['actuation_modes'] = exp.native_actuation_modes_probe(mj, np, model, bindings, free)
                native_checks.append(dict(checked, trial=label))
                model.opt.timestep = dt
                require(tau >= 2*dt, 'Response faster than declared timestep safety boundary')
                if not powered: model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_ACTUATION)
                initial = copy.deepcopy(nominal)
                if angle:
                    initial['local_rotations'][rig.root] = list(bridge.axis_angle((1., 0., 0.), math.radians(angle)))
                    initial['root_position'][2] += .001-pp.proxy_minimum_z(geoms, *rig.forward(initial['local_rotations'], initial['root_position']))
                floor = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'floor'))
                observer = observer_mod.ContactObserver(mj, np, model, floor, policy['enabled_pairs'])
                t = exp.run_trial(mj, np, model, mapping, rig, profile, pp, ground, bridge, bindings,
                                  free, initial, target, label, duration, powered, folder,
                                  check_fall=powered, contact_observer=observer)
                t['independent_clearance'] = q37.audit_canonical(folder, t, rig, upper, surface, policy, bridge)
                t['self_contacts_enabled'] = True
                trials.append(t)
                bridge.save_json_new(folder/(label+'_clearance.json'), t['independent_clearance'])
                s = t['self_contact_observations']
                print(f'STEP37B_RECORDED {name}/{label}: gap={1000*s["minimum_gap_capped_m"]:.6f}mm '
                      f'peak_self_force={s["peak_self_normal_force_N"]:.3f}N', flush=True)
            verdict = bounded_outcome(q37, prior, trials)
            bridge.ensure_unchanged(snapshots)
            verify_recorded_outputs(bridge, folder, trials)
            report = {'schema': SCHEMA, 'status': 'POSTURE_HOLD_EXPERIMENT_COMPLETE',
                      'experiment_status': 'CONTACT_RESPONSE_RECIPE_COMPLETE',
                      'actuation_status': 'MUJOCO_ACTUATION_VERIFIED',
                      'self_contact_status': 'BOUNDED_SELF_CONTACT_QUALIFIED' if verdict['passed'] else 'SELF_CONTACT_NOT_QUALIFIED',
                      'standing_status': 'BOUNDED_POSTURE_HOLD_ESTABLISHED' if verdict['previous_hold_cases_preserved'] else 'STANDING_NOT_ESTABLISHED',
                      'response_recipe': recipe_record(name, tau), 'model_file': 'actuated_model.xml',
                      'model_sha256': digest(xml.encode()), 'prior_step37_sha256': plan['prior_report_sha256'],
                      'collision_policy_source': 'data/mujoco_step37/collision_policy.json',
                      'collision_policy_source_sha256': digest(snapshots[str(root/'data/mujoco_step37/collision_policy.json')]),
                      'mujoco_version': mj.__version__, 'criteria': control.CRITERIA,
                      'native_checks': native_checks, 'qualification': verdict, 'trials': trials,
                      'simulation_steps': sum(t['integration_steps'] for t in trials), 'inputs_unchanged': True,
                      'automatic_promotion': False,
                      'limitations': limitations()}
            if name == 'tau10ms':
                reproduction = baseline_reproduction(prior, trials)
                report['baseline_reproduction'] = reproduction
            bridge.save_json_new(folder/'report.json', report)
            reports.append(report)
            print('STEP37B_RECIPE_COMPLETE', name, report['self_contact_status'], flush=True)
            if name == 'tau10ms':
                bridge.save_json_new(out/'baseline_reproduction.json', reproduction)
                require(reproduction['passed'], 'Original response did not reproduce within the declared numerical comparison; study stopped')
        bridge.ensure_unchanged(snapshots)
        summaries = [small_summary(r) for r in reports]
        result = {'schema': SCHEMA, 'status': 'CONTACT_RESPONSE_STUDY_COMPLETE', 'plan': plan,
                  'prior_report_sha256': plan['prior_report_sha256'], 'baseline_reproduction': reproduction,
                  'recipes': summaries,
                  'bounded_passes': [r['response_recipe']['name'] for r in reports if r['qualification']['passed']],
                  'recipe_reports': [{'path': str((p/'report.json').relative_to(root)),
                                      'sha256': digest((p/'report.json').read_bytes())} for p in directories[1:]],
                  'implementation_sha256': {str(Path(p).relative_to(root)) if Path(p).is_relative_to(root)
                                           else Path(p).name: digest(b) for p, b in snapshots.items() if p.endswith('.py')},
                  'simulation_steps': sum(r['simulation_steps'] for r in reports), 'inputs_unchanged': True,
                  'automatic_promotion': False, 'elapsed_seconds': time.monotonic()-started,
                  'limitations': limitations()}
        bridge.save_json_new(out/'report.json', result)
        print('CONTACT_RESPONSE_STUDY_COMPLETE', flush=True)
        print('Bounded passes:', result['bounded_passes'], '(no model automatically adopted)', flush=True)
        print('Report:', out/'report.json', flush=True)
        return result
    except BaseException as error:
        failure = {'status': 'CONTACT_RESPONSE_STUDY_EXECUTION_FAILED', 'error_type': type(error).__name__,
                   'error': str(error), 'current_directory': str(current.relative_to(root)),
                   'partial_outputs_preserved': True, 'automatic_promotion': False}
        for p in {out, current}:
            if p.is_dir():
                try: bridge.save_json_new(p/'failure.json', failure)
                except Exception: pass
        raise


def limitations():
    return ['Contact-response engineering study, not human tissue or impact calibration.',
            'Only one normal-contact time constant changes uniformly; tangential response is held fixed explicitly.',
            'No geometry, mass, collision exclusions, ground law, controller gain or verdict threshold edits.',
            'No source files, accepted models, old recordings or Blender scenes overwritten.',
            'Five fixed trials per recipe; negative outcomes retained; no adaptive search or automatic promotion.',
            'Two timesteps are a sensitivity test, not continuous-time nonpenetration or a convergence proof.',
            'The 5 mm contact budget is unchanged and is not a production label-geometry tolerance.',
            'Attachment exclusions and articulated-foot proxy differences are inherited, not resolved.',
            'Higher contact forces can accompany less penetration; peak forces are reported, not human-safety qualified.',
            'Original no-self-contact negative control is referenced from Step 37, not rerun or counted as new steps.',
            'No new choreography, balance planner, multi-person dynamics, rendering or training.']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='.')
    parser.add_argument('--output-name', default='mujoco_step37b')
    try:
        run(parser.parse_args())
    except Exception as error:
        print('STEP37B_STOP:', error, file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == '__main__': main()
