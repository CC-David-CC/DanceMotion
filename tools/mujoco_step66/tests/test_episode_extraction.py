#!/usr/bin/env python3
"""Differential wiring tests against the exact accepted Step50 inline episode.

These are controlled dependency responses, not a native simulation or physical
qualification. The original body is extracted from the accepted source, so the
test does not maintain a second handwritten approximation of that implementation.
The accepted PrefixCheck and observation-quality arithmetic execute unchanged.
"""
from __future__ import annotations

import argparse
import ast
import copy
from contextlib import ExitStack, redirect_stdout
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import textwrap
from types import SimpleNamespace as NS
import unittest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
SHARED_SOURCE = PACKAGE / 'payload/support_aware_episode.py'
PATCHED_STUDY = PACKAGE / 'payload/whole_study.py'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--project', type=Path, required=True,
                    help='Existing DanceMotion project; read-only inputs for these tests')
parser.add_argument('--accepted-study', type=Path,
                    default=HERE / 'fixtures/whole_study_before.py')
parser.add_argument('--report', type=Path,
                    help='Defaults to PROJECT/data/mujoco_step50/report.json')
parser.add_argument('--results', type=Path,
                    help='Optional JSON result file outside this package; otherwise print only')
ARGS = parser.parse_args()
ARGS.project = ARGS.project.resolve()
ARGS.report = ARGS.report or ARGS.project / 'data/mujoco_step50/report.json'
if ARGS.results is not None and ARGS.results.resolve().is_relative_to(PACKAGE.resolve()):
    parser.error('--results must be outside the package directory')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def imported(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EPISODE = imported('step66_extracted_episode_under_test', SHARED_SOURCE)
FALL = imported('accepted_fall_metrics_for_extraction_test',
                ARGS.project / 'tools/mujoco_step47_r2/fall_metrics.py')
REPORT = json.loads(ARGS.report.read_text())
ACCEPTED_SOURCE = ARGS.accepted_study.read_text()
PATCHED_SOURCE = (PATCHED_STUDY).read_text()
ACCEPTED_AST = ast.parse(ACCEPTED_SOURCE)
PATCHED_AST = ast.parse(PATCHED_SOURCE)
COMPOSER_AST = next(node for node in ACCEPTED_AST.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'combine_verdict')
COMPOSER_GLOBALS = {'copy': copy, 'require': require}
exec(compile(ast.Module(body=[COMPOSER_AST], type_ignores=[]),
             str(ARGS.accepted_study), 'exec'), COMPOSER_GLOBALS)
COMPOSE = COMPOSER_GLOBALS['combine_verdict']
START = ACCEPTED_SOURCE.index('            tm=mj.MjModel.from_xml_string(cp.xml.decode());tm.opt.timestep=dt\n')
STOP = ACCEPTED_SOURCE.index("            trials.append(trial);save_new(out/(label+'_evaluation.json'),trial)\n", START)
ORIGINAL_BODY = textwrap.dedent(ACCEPTED_SOURCE[START:STOP])
ORIGINAL_FUNCTION = 'def original_episode():\n' + textwrap.indent(ORIGINAL_BODY, '    ') + '\n    return trial\n'


class Reference:
    def __init__(self, specification):
        self.value = copy.deepcopy(specification)

    def specification(self):
        return copy.deepcopy(self.value)


class ControlledFailure(RuntimeError):
    pass


class ControlledDependencies:
    """Record the episode's interactions without implementing any dynamics."""
    def __init__(self, item, specification, *, failure=None, counter_error=False,
                 prefix_incomplete=False, prefix_delta=False, changed_sha=False,
                 failed_motion=False):
        self.item = copy.deepcopy(item)
        self.reference = Reference(specification)
        self.calls = []
        self.streams = []
        self.failure = failure
        self.counter_error = counter_error
        self.prefix_incomplete = prefix_incomplete
        self.prefix_delta = prefix_delta
        self.changed_sha = changed_sha
        self.failed_motion = failed_motion
        self.duration = specification['timeline']['duration_s']
        self.dt = item['timestep_s']
        self.count = round(self.duration / self.dt) + 1
        self.xml = b'<controlled-dependency-model/>'
        self.base = object()
        self.mapping = {'root': {'qpos_address': 0}}
        self.channels = ['controlled-channel']
        self.initial = {'root_position': [0., 0., 1.]}
        self.policy = {'enabled_pairs': [['left', 'right']]}
        self.shift = .0123
        self.bindings = [{'joint': 'controlled-channel'}]
        self.free = list(range(6))
        self.np = object()
        self.canonical = gzip.compress(json.dumps({
            'scope': 'Controlled extraction-test bytes; not physical evidence',
            'declared_timeline': specification['timeline'], 'timestep_s': self.dt,
        }, sort_keys=True).encode() + b'\n', mtime=0)
        self.canonical_sha = digest(self.canonical)
        self.native_rows = None
        self.fall = None
        self.controller = None
        self.r = NS(rig=NS(root='root'), profile={}, pp=object(), ground=object(),
                    bridge=object(), upper=object(), surface=object(),
                    sp=NS(derivatives=object()), control=NS(CRITERIA={'bound': 1.}),
                    bm=NS(PROFILE={'schema': 'accepted-support-aware-policy'}),
                    mm=NS(NOMINAL_LIMITS={'bound': 1.}))
        self.mj = NS(MjModel=NS(from_xml_string=self.model),
                     mjtObj=NS(mjOBJ_GEOM=5), mj_name2id=self.geometry_id)
        self.r.exp = NS(bind_actuators=self.bind_actuators, run_trial=self.run_trial)
        self.r.bp = NS(BalancePolicy=self.balance)
        self.r.observer = NS(ContactObserver=self.contacts)
        self.r.fo = NS(FallObserver=self.fall_observer)
        self.r.oldstudy = NS(ObservedPolicy=self.observed)
        self.r.q37 = NS(audit_canonical=self.clearance)
        self.r.tm = NS(relative_probe=self.relative, analyze=self.analyze,
                       verdict=self.motion_verdict)
        self.r.lm = NS(analyze=self.lower_analyze, verdict=self.lower_verdict)
        self.r.fm = NS(PrefixCheck=self.prefix, outcomes=self.quality)

    def call(self, name, *values):
        self.calls.append((name, *values))
        if self.failure == name:
            raise ControlledFailure(name)

    def model(self, xml):
        self.call('model', xml)
        return NS(opt=NS(timestep=None))

    def geometry_id(self, model, kind, name):
        self.call('geometry_id', kind, name, model.opt.timestep)
        return 7

    def bind_actuators(self, mj, np, model, base, rig, profile, mapping, channels):
        assert (mj, np, base, rig, profile, mapping, channels) == (
            self.mj, self.np, self.base, self.r.rig, self.r.profile, self.mapping, self.channels)
        self.call('bind_actuators', model.opt.timestep)
        return self.bindings, self.free

    def prefix(self, rows, dt, stop):
        self.call('prefix', len(rows), dt, stop)
        return FALL.PrefixCheck(rows, dt, stop)

    def balance(self, mj, model, mapping, rig, reference, bindings, free,
                derivatives, shift, stream):
        assert (mj, mapping, rig, reference, bindings, free, derivatives) == (
            self.mj, self.mapping, self.r.rig, self.reference, self.bindings,
            self.free, self.r.sp.derivatives)
        self.call('balance', shift, model.opt.timestep)
        self.streams.append(stream)
        self.controller = NS(calls=0, stream=stream, summary=self.summary)
        return self.controller

    def contacts(self, mj, np, model, floor, pairs):
        assert mj is self.mj and np is self.np
        self.call('contacts', floor, pairs, model.opt.timestep)
        return NS(floor=floor)

    def fall_observer(self, contacts, mj, np, mapping, root, reference,
                      prefix, criteria, height, stream):
        assert (mj, np, mapping, reference, criteria) == (
            self.mj, self.np, self.mapping, self.reference, self.r.control.CRITERIA)
        self.call('fall_observer', contacts.floor, root, height, prefix is not None)
        self.streams.append(stream)
        self.fall = NS(prefix=prefix, stream=stream, events=NS(report=self.events))
        return self.fall

    def observed(self, fall, controller):
        assert fall is self.fall and controller is self.controller
        self.call('observed_policy')
        return NS(fall=fall, controller=controller)

    def run_trial(self, mj, np, model, mapping, rig, profile, pp, ground,
                  bridge, bindings, free, initial, reference, label, duration,
                  record, out, **kwargs):
        assert (mj, np, mapping, rig, profile, pp, ground, bridge, bindings,
                free, initial, reference) == (self.mj, self.np, self.mapping,
                self.r.rig, self.r.profile, self.r.pp, self.r.ground,
                self.r.bridge, self.bindings, self.free, self.initial, self.reference)
        assert kwargs['contact_observer'].fall is self.fall
        assert kwargs['control_policy'] is self.controller
        assert kwargs['check_fall'] is False and record is True
        self.fall.stream.write(b'{"scope":"controlled observer response"}\n')
        self.controller.stream.write(b'{"scope":"controlled controller response"}\n')
        self.call('run_trial', label, duration, model.opt.timestep, record, sorted(kwargs))
        if self.fall.prefix is not None:
            rows = self.fall.prefix.rows
            count = len(rows) - int(self.prefix_incomplete)
            for index, row in enumerate(rows[:count]):
                current = row
                if self.prefix_delta and index == count // 2:
                    current = copy.deepcopy(row)
                    current['qpos'][0] += 1e-5
                self.fall.prefix.check(index, current)
        self.controller.calls = self.count - int(self.counter_error)
        canonical_file = label + '_canonical.jsonl.gz'
        with (out / canonical_file).open('xb') as stream:
            stream.write(self.canonical)
        return {'label': label, 'timestep_s': self.dt, 'duration_s': duration,
                'completed': True, 'trace_samples': self.count,
                'integration_steps': self.count - 1, 'canonical_file': canonical_file,
                'canonical_sha256': digest(b'changed') if self.changed_sha else self.canonical_sha,
                'canonical_samples': round(duration * 100) + 1,
                'minimum_contact_distance_m': -.001,
                'self_contact_observations': {'minimum_gap_capped_m': 0.},
                'maximum_limit_excess_deg': 0., 'pose_assignments_after_initialization': 0,
                'external_forces_or_root_actuators': False}

    def events(self, duration):
        self.call('events', duration)
        return {'events': {}, 'fall_detected': False, 'states_observed': self.count,
                'post_fall_observation_s': None, 'nonsole_landing_observed': False}

    def summary(self):
        self.call('summary')
        return {'calls': self.controller.calls}

    def clearance(self, out, trial, rig, upper, surface, policy, bridge):
        assert (rig, upper, surface, policy, bridge) == (
            self.r.rig, self.r.upper, self.r.surface, self.policy, self.r.bridge)
        self.call('clearance', trial['label'])
        return {'capsules': {'within_experimental_5mm_contact_budget': True}}

    def relative(self, reference):
        assert reference is self.reference
        self.call('relative_probe')
        return {'probe': 'chest-relative-pelvis'}

    def analyze(self, mj, np, model, out, trial, reference, bindings, mapping, bridge, relative):
        assert (mj, np, reference, bindings, mapping, bridge) == (
            self.mj, self.np, self.reference, self.bindings, self.mapping, self.r.bridge)
        self.call('motion_analyze', relative)
        return {'controlled_metric': 0., 'relative': relative}

    def base_verdict(self, relative):
        checks = {'tracking': not self.failed_motion, 'native_completed': True}
        if relative is not None:
            checks['relative_tracking'] = True
        return {'passed': all(checks.values()), 'checks': checks,
                'status': 'BOUNDED_JOINT_MOTION_ESTABLISHED',
                'failed_checks': [k for k, value in checks.items() if not value]}

    def motion_verdict(self, trial, metrics, clearance, reference, limits, relative):
        assert reference is self.reference and limits is self.r.mm.NOMINAL_LIMITS
        self.call('motion_verdict', relative)
        return self.base_verdict(relative)

    def lower_analyze(self, out, trial, reference, bridge):
        assert reference is self.reference and bridge is self.r.bridge
        self.call('lower_analyze')
        return {'controlled_lower_metric': 0.}

    def lower_verdict(self, trial, metrics, reference):
        assert reference is self.reference
        self.call('lower_verdict')
        return {'passed': True, 'checks': {'lower_tracking': True}}

    def quality(self, trial, events, clearance):
        self.call('observation_quality')
        return FALL.outcomes(trial, events, clearance)

    def witness(self):
        domains = EPISODE.measurement_domains(self.reference)
        relative = {'probe': 'chest-relative-pelvis'} if 'relative_orientation' in domains else None
        lower = {'checks': {'lower_tracking': True}} if 'lower_body' in domains else None
        base = self.base_verdict(relative)
        base['checks'] = {key: True for key in base['checks']}
        verdict = COMPOSE(base, lower, {'fall_detected': False})
        trial = {'completed': True, 'motion_verdict': verdict,
                 'duration_s': self.duration, 'timestep_s': self.dt,
                 'canonical_sha256': self.canonical_sha}
        rows = [{'time_seconds': index * self.dt,
                 **{key: [float(index % 11) / 100.] for key in FALL.PREFIX_ABS_TOL}}
                for index in range(self.count)]
        return trial, rows

    def execute(self, out, *, historical=False, baseline=None):
        if historical:
            namespace = {'r': self.r, 'mj': self.mj, 'np': self.np, 'cp': NS(xml=self.xml),
                         'base': self.base, 'mapping': self.mapping, 'channels': self.channels,
                         'initial': self.initial, 'reference': self.reference,
                         'label': self.item['label'], 'duration': self.duration, 'dt': self.dt,
                         'out': out, 'policy': self.policy, 'shift': self.shift,
                         'item': self.item, 'baseline': {self.item['baseline_label']: baseline},
                         'combine_verdict': COMPOSE, 'digest': digest, 'require': require,
                         'ExitStack': ExitStack, 'gzip': gzip}
            exec(compile(ORIGINAL_FUNCTION, str(ARGS.accepted_study), 'exec'), namespace)
            with redirect_stdout(io.StringIO()):
                return namespace['original_episode']()
        trial = EPISODE.run_episode(
            self.r, self.mj, self.np, model_xml=self.xml, base_model=self.base,
            mapping=self.mapping, channels=self.channels, initial=self.initial,
            reference=self.reference, label=self.item['label'], duration_s=self.duration,
            timestep_s=self.dt, output_dir=out, collision_policy=self.policy,
            com_reference_ground_alignment_z_m=self.shift, combine_verdict=COMPOSE,
            baseline=baseline)
        trial['group'] = self.item['group']
        return trial


ITEMS = REPORT['plan']['trial_plan']
TRIALS = {trial['label']: trial for trial in REPORT['trials']}


def context(label='whole_left_1000hz', **kwargs):
    item = next(item for item in ITEMS if item['label'] == label)
    return ControlledDependencies(item, TRIALS[label]['reference'], **kwargs)


class ExtractionTests(unittest.TestCase):
    def assert_streams_closed(self, fixture):
        self.assertEqual(len(fixture.streams), 2)
        self.assertTrue(all(stream.closed for stream in fixture.streams))

    def test_all_ten_original_trials_equal_exact_inline_wiring(self):
        for item in ITEMS:
            with self.subTest(label=item['label']), tempfile.TemporaryDirectory() as td:
                original = context(item['label'])
                extracted = context(item['label'])
                oldout = Path(td) / 'original'; oldout.mkdir()
                newout = Path(td) / 'extracted'; newout.mkdir()
                witness = original.witness() if item['baseline_label'] else None
                before = original.execute(oldout, historical=True, baseline=witness)
                after = extracted.execute(newout, baseline=copy.deepcopy(witness))
                self.assertEqual(before, after)
                self.assertEqual(original.calls, extracted.calls)
                self.assertEqual({p.name: p.read_bytes() for p in oldout.iterdir()},
                                 {p.name: p.read_bytes() for p in newout.iterdir()})
                self.assert_streams_closed(original)
                self.assert_streams_closed(extracted)

    def test_all_real_recorded_reference_domains_match_historical_behavior(self):
        for item in ITEMS:
            with self.subTest(label=item['label']):
                expected = {'lower_body'} if item['group'] == 'regression' else (
                    {'relative_orientation'} if item['group'] == 'transfer' else
                    {'lower_body', 'relative_orientation'})
                self.assertEqual(EPISODE.measurement_domains(context(item['label']).reference), expected)

    def test_step66_whole_body_baseline_uses_both_measurements(self):
        for label in ('whole_left_1000hz', 'whole_left_2000hz'):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                fixture = context(label)
                fixture.item['label'] = 'regression_left_' + label.rsplit('_', 1)[1]
                fixture.item['group'] = 'regression'
                trial = fixture.execute(Path(td), baseline=fixture.witness())
                self.assertTrue(trial['prefix_reproduction']['passed'])
                self.assertEqual(trial['prefix_reproduction']['states_checked'], fixture.count)
                self.assertIn('relative_tracking', trial['motion_verdict']['checks'])
                self.assertIn('lower_tracking', trial['motion_verdict']['checks'])

    def test_measurements_do_not_depend_on_condition_label_or_study_group(self):
        sequences = []
        for label, group in [('arbitrary_new_condition', 'unknown'), ('regression_left', 'regression')]:
            with tempfile.TemporaryDirectory() as td:
                fixture = context()
                fixture.item.update(label=label, group=group)
                fixture.execute(Path(td))
                sequences.append([name for name, *values in fixture.calls])
        self.assertEqual(sequences[0], sequences[1])
        self.assertIn('lower_analyze', sequences[0]); self.assertIn('relative_probe', sequences[0])

    def test_partial_measurement_systems_fail_before_native_wiring_or_files(self):
        for joint in ('left_knee', 'thoracic'):
            with self.subTest(joint=joint), tempfile.TemporaryDirectory() as td:
                fixture = context()
                del fixture.reference.value['timeline']['tracks'][joint]
                with self.assertRaisesRegex(ValueError, 'requires'):
                    fixture.execute(Path(td))
                self.assertEqual(fixture.calls, [])
                self.assertEqual(list(Path(td).iterdir()), [])

    def test_bad_clock_and_unsafe_label_reject_before_native_wiring(self):
        for which in ('clock', 'label'):
            with self.subTest(which=which), tempfile.TemporaryDirectory() as td:
                fixture = context()
                if which == 'clock': fixture.duration += 1
                else: fixture.item['label'] = '../elsewhere'
                with self.assertRaises(ValueError): fixture.execute(Path(td))
                self.assertEqual(fixture.calls, [])
                self.assertEqual(list(Path(td).iterdir()), [])

    def test_real_prefix_checker_rejects_changed_state(self):
        with tempfile.TemporaryDirectory() as td:
            fixture = context(prefix_delta=True)
            with self.assertRaisesRegex(ValueError, 'Failed prefix reproduction: qpos'):
                fixture.execute(Path(td), baseline=fixture.witness())
            self.assert_streams_closed(fixture)

    def test_missing_prefix_state_or_changed_canonical_bytes_reject(self):
        for option in ('prefix_incomplete', 'changed_sha'):
            with self.subTest(option=option), tempfile.TemporaryDirectory() as td:
                fixture = context(**{option: True})
                with self.assertRaisesRegex(ValueError, 'recording did not reproduce'):
                    fixture.execute(Path(td), baseline=fixture.witness())
                self.assert_streams_closed(fixture)

    def test_changed_baseline_verdict_rejects(self):
        with tempfile.TemporaryDirectory() as td:
            fixture = context(failed_motion=True)
            with self.assertRaisesRegex(ValueError, 'motion verdict changed'):
                fixture.execute(Path(td), baseline=fixture.witness())
            self.assert_streams_closed(fixture)

    def test_unqualified_or_wrong_clock_baseline_rejects_before_streams(self):
        for field, value in (('completed', False), ('timestep_s', .002), ('duration_s', 12.)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as td:
                fixture = context()
                witness = fixture.witness(); witness[0][field] = value
                with self.assertRaises(ValueError): fixture.execute(Path(td), baseline=witness)
                self.assertEqual(fixture.streams, [])
                self.assertEqual(list(Path(td).iterdir()), [])

    def test_controller_coverage_gate_is_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            fixture = context(counter_error=True)
            with self.assertRaisesRegex(ValueError, 'Controller coverage incomplete'):
                fixture.execute(Path(td))
            self.assert_streams_closed(fixture)
            self.assertNotIn('clearance', [name for name, *values in fixture.calls])

    def test_native_or_measurement_failure_propagates_and_closes_recordings(self):
        for where in ('run_trial', 'clearance', 'motion_analyze'):
            with self.subTest(where=where), tempfile.TemporaryDirectory() as td:
                fixture = context(failure=where)
                with self.assertRaisesRegex(ControlledFailure, where): fixture.execute(Path(td))
                self.assert_streams_closed(fixture)
                for path in Path(td).glob('*_observations.jsonl.gz'):
                    self.assertIn(b'controlled observer', gzip.decompress(path.read_bytes()))
                for path in Path(td).glob('*_controller.jsonl.gz'):
                    self.assertIn(b'controlled controller', gzip.decompress(path.read_bytes()))

    def test_failed_motion_remains_a_completed_unapproved_observation(self):
        with tempfile.TemporaryDirectory() as td:
            fixture = context(failed_motion=True)
            trial = fixture.execute(Path(td))
            self.assertTrue(trial['completed'])
            self.assertFalse(trial['motion_verdict']['passed'])
            self.assertTrue(trial['observation_quality']['observation_completed'])
            self.assertFalse(trial['observation_quality']['approved_as_training_data'])
            self.assertFalse(trial['observation_quality']['recording_is_a_successful_declared_motion'])

    def test_unrelated_historical_functions_are_ast_identical(self):
        before = {node.name: node for node in ACCEPTED_AST.body if isinstance(node, ast.FunctionDef)}
        after = {node.name: node for node in PATCHED_AST.body if isinstance(node, ast.FunctionDef)}
        for name in ('combine_verdict', 'overall', 'baseline_records', 'review_packet', 'main'):
            with self.subTest(name=name):
                if name in before:
                    self.assertEqual(ast.dump(before[name]), ast.dump(after[name]))

    def test_historical_loop_has_one_shared_call_and_no_duplicate_executor(self):
        run = next(node for node in PATCHED_AST.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
        loops = [node for node in ast.walk(run) if isinstance(node, ast.For)
                 and isinstance(node.iter, ast.Name) and node.iter.id == 'schedule']
        self.assertEqual(len(loops), 1)
        calls = [ast.unparse(node.func) for node in ast.walk(loops[0]) if isinstance(node, ast.Call)]
        self.assertEqual(calls.count('episode.run_episode'), 1)
        for forbidden in ('r.exp.run_trial', 'r.bp.BalancePolicy', 'r.q37.audit_canonical',
                          'r.tm.analyze', 'r.lm.analyze', 'r.fo.FallObserver'):
            self.assertNotIn(forbidden, calls)
        shared_ast = ast.parse((SHARED_SOURCE).read_text())
        shared_calls = [ast.unparse(node.func) for node in ast.walk(shared_ast) if isinstance(node, ast.Call)]
        self.assertEqual(shared_calls.count('r.exp.run_trial'), 1)
        for call in shared_calls:
            self.assertFalse(call.endswith(('.mj_step', '.mj_step1', '.mj_step2')))


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ExtractionTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    artifact = {
        'status': 'EPISODE_EXTRACTION_CONSTRUCTED_TESTS_PASSED' if result.wasSuccessful() else 'FAILED',
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'differential_historical_trials': len(ITEMS),
        'baseline_rate_checks_hz': [1000, 2000],
        'historical_source_sha256': digest(ARGS.accepted_study.read_bytes()),
        'historical_inline_body_sha256': digest(ORIGINAL_BODY.encode()),
        'shared_executor_sha256': digest((SHARED_SOURCE).read_bytes()),
        'patched_historical_study_sha256': digest((PATCHED_STUDY).read_bytes()),
        'real_reference_report_sha256': digest(ARGS.report.read_bytes()),
        'prefix_and_quality_source_sha256': digest((ARGS.project / 'tools/mujoco_step47_r2/fall_metrics.py').read_bytes()),
        'test_source_sha256': digest(Path(__file__).read_bytes()),
        'scope': 'Differential execution wiring under controlled dependency responses, plus accepted PrefixCheck and quality arithmetic. No native integration or physical qualification.',
    }
    if ARGS.results is not None:
        ARGS.results.write_text(json.dumps(artifact, indent=2) + '\n')
    print(json.dumps(artifact, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
