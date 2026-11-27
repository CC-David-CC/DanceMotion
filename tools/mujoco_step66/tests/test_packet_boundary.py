#!/usr/bin/env python3
"""Exercise the real Step66 return writer/verifier with constructed stream bytes.

No native engine, motion metric, physical qualification or accepted recording is
used as a test substitute. Tiny native-shaped streams exist only to exercise
archive selection, byte preservation, provenance and failure publication.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import warnings
from zipfile import ZipFile, ZIP_DEFLATED

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--package', type=Path, default=HERE.parent,
                    help="Defaults to this test suite's package parent")
parser.add_argument('--results', type=Path,
                    help='Optional new result file outside the package; otherwise print only')
ARGS = parser.parse_args()
SOURCE = ARGS.package.resolve()
if ARGS.results is not None:
    destination = ARGS.results.resolve()
    if destination.is_relative_to(SOURCE) or destination.is_relative_to(HERE.parent.resolve()):
        parser.error('--results must be outside the package directory')
    if ARGS.results.exists():
        parser.error('--results already exists; choose a new result file')
SOURCE_BYTES = {path.relative_to(SOURCE).as_posix(): path.read_bytes()
                for path in SOURCE.rglob('*') if path.is_file() and '__pycache__' not in path.parts}
SUBJECT_FILES = ('dm66_results.py', 'dm66_common.py', 'dm66_reference.py')
MODULE_NAMES = ('dm66_results', 'dm66_common', 'dm66_reference')
PACKAGE = 'tools/mujoco_step66'
WORK = 'data/mujoco_step66'
RECEIPT = 'data/step66_episode_installation.json'
JOINTS = ('pelvis', 'lumbar', 'thoracic', 'chest', 'neck', 'head',
          'left_shoulder', 'left_elbow', 'left_wrist', 'left_palm', 'left_fingertip',
          'right_shoulder', 'right_elbow', 'right_wrist', 'right_palm', 'right_fingertip',
          'left_hip', 'left_knee', 'left_ankle', 'left_hindfoot', 'left_midfoot',
          'left_forefoot', 'left_mtp', 'left_toe', 'right_hip', 'right_knee',
          'right_ankle', 'right_hindfoot', 'right_midfoot', 'right_forefoot',
          'right_mtp', 'right_toe')
SCOPE = 'CONSTRUCTED ARCHIVE TEST ONLY: no simulated or physically qualified motion.'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def write(root, relative, raw):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return path


def stream(rows):
    # Deliberate whitespace tests byte selection rather than JSON reserialization.
    lines = [b'  ' + json.dumps(row, allow_nan=False, separators=(',', ':')).encode() + b' '
             for row in rows]
    return gzip.compress(b'\n'.join(lines) + b'\n', mtime=0), lines


class Project:
    def __init__(self, root):
        self.root = root
        self.package = root / PACKAGE
        self.out = root / WORK
        self.out.mkdir(parents=True)
        for relative, raw in SOURCE_BYTES.items():
            write(self.package, relative, raw)
        self.backup = 'data/source_backups/constructed-step66-migration'
        destinations = {
            'src/support_aware_episode.py': 'payload/support_aware_episode.py',
            'tools/mujoco_step50/whole_study.py': 'payload/whole_study.py',
            'tools/mujoco_step50/checkpoint.json': 'payload/step50_checkpoint.json',
            'tools/mujoco_step50/SHA256SUMS.json': 'payload/step50_SHA256SUMS.json',
        }
        migration = {'schema': 'dancemotion.step66.shared_episode_migration.v1',
                     'purpose': SCOPE, 'files': {}}
        self.originals = {}
        self.installed = {}
        for relative, payload in destinations.items():
            after = SOURCE_BYTES[payload]
            before = None if relative.startswith('src/') else (
                SOURCE_BYTES['tests/fixtures/whole_study_before.py'] if relative.endswith('whole_study.py')
                else encoded({'scope': SCOPE, 'before': relative}))
            self.installed[relative] = after
            write(root, relative, after)
            migration['files'][relative] = {'before': None if before is None else sha(before),
                                            'after': sha(after), 'payload': payload}
            if before is not None:
                self.originals[self.backup + '/' + relative] = before
                write(root, self.backup + '/' + relative, before)
        write(root, self.backup + '/migration.json', encoded(migration))
        self.receipt = {'schema': 'dancemotion.step66.shared_episode_installation.v1',
                        'migration': migration, 'backup_directory': self.backup,
                        'historical_reports_rewritten': False, 'semantics': SCOPE}
        write(root, RECEIPT, encoded(self.receipt))
        write(self.package, 'migration.json', encoded(migration))
        package_manifest = {path.relative_to(self.package).as_posix(): sha(path.read_bytes())
                            for path in self.package.rglob('*')
                            if path.is_file() and path.name != 'SHA256SUMS.json'}
        write(self.package, 'SHA256SUMS.json', encoded(package_manifest))
        self.metadata = {
            'plan.json': encoded({'scope': SCOPE, 'bounded_fixture_duration_s': .025}),
            'preflight.json': encoded({'scope': SCOPE, 'simulation_steps': 0}),
            'lineage.json': encoded({'scope': SCOPE, 'split_assignment': 'unassigned'}),
            'native_execution.log': b'Constructed log; no engine was started.\n',
            'native_process.json': encoded({'scope': SCOPE, 'child_started': False}),
        }
        for name, raw in self.metadata.items():
            write(self.out, name, raw)
        self.trials = []
        self.native_bytes = {}
        self.telemetry_lines = {}

    def add_trial(self, label='constructed_1000hz', dt=.001, passed=True):
        steps = round(.025 / dt)
        times = [0. if i == 0 else math.nextafter(i * dt, math.inf) for i in range(steps + 1)]
        rows = [{'time_seconds': t, 'qpos': [0., 0., 1., 1., 0., 0., 0.],
                 'target_qpos': [0., 0., 1., 1., 0., 0., 0.], 'qvel': [0.] * 6,
                 'ctrl': [0.], 'actuator_force_Nm': [0.],
                 'floor_force_world_N': [0., 0., 0.], 'active_floor_contacts': 0,
                 'minimum_contact_distance_m': 0., 'pelvis_z_m': 1., 'root_tilt_deg': 0.,
                 'com_m': [0., 0., 1.], 'com_velocity_m_s': [0., 0., 0.],
                 'joint_rms_error_rad': 0., 'joint_max_error_rad': 0., 'saturated_channels': 0,
                 'joint_limit_excess_deg': 0., 'self_contacts': [], 'self_gap_capped_m': 0.,
                 'self_gap_pair': None} for t in times]
        stride = round(.01 / dt)
        selected = [i for i in range(steps + 1) if i % stride == 0 or i == steps]
        canonical = [{'time_seconds': times[i], 'person': {
            'id': 'constructed_archive_actor', 'root_position': [0., 0., 1.],
            'local_rotations': {joint: [1., 0., 0., 0.] for joint in JOINTS}}} for i in selected]
        trace_file = label + '.jsonl.gz'
        canonical_file = label + '_canonical.jsonl.gz'
        dense_raw, _ = stream(rows)
        canonical_raw, _ = stream(canonical)
        trial = {'label': label, 'timestep_s': dt, 'duration_s': times[-1],
                 'completed': True, 'integration_steps': steps, 'trace_samples': steps + 1,
                 'trace_file': trace_file, 'trace_sha256': sha(dense_raw),
                 'canonical_file': canonical_file, 'canonical_sha256': sha(canonical_raw),
                 'canonical_samples': len(canonical),
                 'motion_verdict': {'passed': passed, 'checks': {'constructed_only': passed},
                                    'failed_checks': [] if passed else ['constructed_only'],
                                    'status': 'CONSTRUCTED_TEST_VERDICT_NOT_PHYSICAL_EVIDENCE'},
                 'fixture_scope': SCOPE}
        for name, raw in ((trace_file, dense_raw), (canonical_file, canonical_raw)):
            write(self.out, name, raw); self.native_bytes[name] = raw
        for key, suffix in (('diagnostic_trace', 'observations'), ('controller_trace', 'controller')):
            file = label + '_' + suffix + '.jsonl.gz'
            raw, lines = stream([{'integration_index': i, 'time_seconds': t,
                                  'fixture_scope': SCOPE, 'constructed_value': i * 17}
                                 for i, t in enumerate(times)])
            write(self.out, file, raw); self.native_bytes[file] = raw
            self.telemetry_lines[file] = lines
            trial[key] = {'file': file, 'sha256': sha(raw), 'states': steps + 1}
        self.trials.append(trial)
        self.publish_metadata()
        return trial

    def publish_metadata(self):
        self.metadata['report.json'] = encoded({'scope': SCOPE, 'trials': self.trials})
        for trial in self.trials:
            self.metadata[trial['label'] + '_evaluation.json'] = encoded(trial)
        for name, raw in self.metadata.items():
            write(self.out, name, raw)


@contextmanager
def project():
    with tempfile.TemporaryDirectory(prefix='dm66-packet-constructed-') as directory:
        fixture = Project(Path(directory))
        old_modules = {name: sys.modules.pop(name, None) for name in MODULE_NAMES}
        sys.path.insert(0, str(fixture.package))
        try:
            fixture.subject = importlib.import_module('dm66_results')
            common = importlib.import_module('dm66_common')
            assert common.HERE == fixture.package
            common.package_check()
            for name in SUBJECT_FILES:
                assert (fixture.package / name).read_bytes() == SOURCE_BYTES[name]
            yield fixture
        finally:
            sys.path.remove(str(fixture.package))
            for name in MODULE_NAMES:
                sys.modules.pop(name, None)
                if old_modules[name] is not None:
                    sys.modules[name] = old_modules[name]


class PacketTests(unittest.TestCase):
    def packet(self, fixture, *, failure=False, name='constructed_return.zip'):
        destination = fixture.root / 'data' / name
        manifest = fixture.subject.return_packet(fixture.root, destination, fixture.trials, failure=failure)
        self.assertEqual(manifest, fixture.subject.verify_return_packet(destination))
        return destination, manifest

    def assert_unverified(self, fixture, archive, manifest, names):
        for name in names:
            path = WORK + '/' + name
            self.assertEqual(archive.read(path), (fixture.out / name).read_bytes())
            record = manifest['files'][path]
            self.assertEqual(record['representation'], 'unverified_or_unfinalized_native_stream_bytes')
            self.assertIs(record['verified_physical_verdict'], False)
            self.assertNotIn(path, manifest['local_native_streams'])

    def test_complete_canonical_bytes_and_exact_native_subsets_at_both_rates(self):
        for dt in (.001, .0005):
            with self.subTest(dt=dt), project() as f:
                trial = f.add_trial(dt=dt)
                destination, manifest = self.packet(f)
                self.assertIs(manifest['execution_failed'], False)
                self.assertEqual(manifest['publication_integrity_errors'], [])
                with ZipFile(destination) as archive:
                    canonical = WORK + '/' + trial['canonical_file']
                    self.assertEqual(archive.read(canonical), f.native_bytes[trial['canonical_file']])
                    self.assertEqual(manifest['files'][canonical]['sha256'], trial['canonical_sha256'])
                    stride = round(.01 / dt)
                    indices = [i for i in range(trial['trace_samples'])
                               if i % stride == 0 or i == trial['integration_steps']]
                    self.assertNotEqual(indices[-1] % stride, 0)
                    for key in ('diagnostic_trace', 'controller_trace'):
                        original = trial[key]['file']
                        name = WORK + '/' + original.removesuffix('.jsonl.gz') + '_review_100hz.jsonl.gz'
                        actual = gzip.decompress(archive.read(name)).splitlines()
                        expected = [f.telemetry_lines[original][i] for i in indices]
                        self.assertEqual(actual, expected)
                        selected_rows = [json.loads(line) for line in actual]
                        self.assertEqual([row['integration_index'] for row in selected_rows], indices)
                        record = manifest['files'][name]
                        self.assertEqual(record['source_sha256'], trial[key]['sha256'])
                        self.assertEqual(record['source_samples'], trial['trace_samples'])
                        self.assertEqual(record['selected_samples'], len(indices))
                        self.assertEqual(record['native_stride'], stride)
                        self.assertIs(record['original_timestamps_and_indices_retained'], True)

    def test_dense_originals_remain_local_with_exact_hashes(self):
        with project() as f:
            trial = f.add_trial()
            destination, manifest = self.packet(f)
            expected = [trial['trace_file'], trial['diagnostic_trace']['file'], trial['controller_trace']['file']]
            self.assertEqual(set(manifest['local_native_streams']), {WORK + '/' + name for name in expected})
            with ZipFile(destination) as archive:
                for name in expected:
                    self.assertNotIn(WORK + '/' + name, archive.namelist())
                    self.assertEqual((f.out / name).read_bytes(), f.native_bytes[name])
                    self.assertEqual(manifest['local_native_streams'][WORK + '/' + name]['sha256'], sha(f.native_bytes[name]))
                    self.assertEqual(manifest['local_native_streams'][WORK + '/' + name]['samples'], trial['trace_samples'])

    def test_complete_output_metadata_package_receipt_and_original_source_backups(self):
        with project() as f:
            f.add_trial()
            destination, manifest = self.packet(f)
            with ZipFile(destination) as archive:
                for name, raw in f.metadata.items():
                    self.assertEqual(archive.read(WORK + '/' + name), raw)
                for path in f.package.rglob('*'):
                    if path.is_file():
                        self.assertEqual(archive.read(PACKAGE + '/' + path.relative_to(f.package).as_posix()), path.read_bytes())
                self.assertEqual(json.loads(archive.read(RECEIPT)), f.receipt)
                for relative, raw in f.installed.items():
                    self.assertEqual(archive.read(relative), raw)
                    self.assertEqual(sha(raw), f.receipt['migration']['files'][relative]['after'])
                for relative, raw in f.originals.items():
                    self.assertEqual(archive.read(relative), raw)
                    source = relative.removeprefix(f.backup + '/')
                    self.assertEqual(sha(raw), f.receipt['migration']['files'][source]['before'])

    def test_completed_failed_motion_is_retained_without_being_regraded(self):
        with project() as f:
            trial = f.add_trial(passed=False)
            destination, manifest = self.packet(f)
            with ZipFile(destination) as archive:
                archived = json.loads(archive.read(WORK + '/' + trial['label'] + '_evaluation.json'))
                self.assertEqual(archived, trial)
                self.assertIs(archived['motion_verdict']['passed'], False)
                self.assertEqual(archive.read(WORK + '/' + trial['canonical_file']), f.native_bytes[trial['canonical_file']])
            self.assertIs(manifest['execution_failed'], False)

    def test_active_partial_stream_without_receipt_is_copied_raw_without_verdict(self):
        with project() as f:
            f.add_trial()
            partial = gzip.compress(b'{"integration_index":0}\n', mtime=0)[:-9]
            name = 'interrupted_active_controller.jsonl.gz'
            write(f.out, name, partial)
            write(f.out, 'native_failure.json', encoded({'scope': SCOPE, 'interrupted': True}))
            destination, manifest = self.packet(f, failure=True)
            self.assertIs(manifest['execution_failed'], True)
            with ZipFile(destination) as archive:
                self.assert_unverified(f, archive, manifest, [name])
                self.assertIn(WORK + '/native_failure.json', archive.namelist())

    def test_changed_finalized_bytes_are_preserved_with_integrity_error(self):
        for key in ('trace_file', 'canonical_file', 'diagnostic_trace', 'controller_trace'):
            with self.subTest(key=key), project() as f:
                trial = f.add_trial()
                name = trial[key]['file'] if isinstance(trial[key], dict) else trial[key]
                write(f.out, name, (f.out / name).read_bytes() + b'changed after receipt')
                destination, manifest = self.packet(f, failure=True)
                self.assertEqual(len(manifest['publication_integrity_errors']), 1)
                self.assertEqual(manifest['publication_integrity_errors'][0]['trial'], trial['label'])
                with ZipFile(destination) as archive:
                    self.assert_unverified(f, archive, manifest, f.native_bytes)
                    self.assertEqual(json.loads(archive.read(WORK + '/' + trial['label'] + '_evaluation.json')), trial)

    def test_matching_receipt_cannot_hide_truncated_gzip_or_reordered_telemetry(self):
        for mutation in ('truncated', 'reordered'):
            with self.subTest(mutation=mutation), project() as f:
                trial = f.add_trial()
                entry = trial['controller_trace']; name = entry['file']
                if mutation == 'truncated':
                    raw = (f.out / name).read_bytes()[:-9]
                else:
                    lines = list(f.telemetry_lines[name]); lines[3], lines[4] = lines[4], lines[3]
                    raw = gzip.compress(b'\n'.join(lines) + b'\n', mtime=0)
                write(f.out, name, raw)
                entry['sha256'] = sha(raw)
                f.publish_metadata()
                destination, manifest = self.packet(f, failure=True)
                self.assertEqual(len(manifest['publication_integrity_errors']), 1)
                with ZipFile(destination) as archive:
                    self.assert_unverified(f, archive, manifest, f.native_bytes)

    def test_missing_recorded_file_does_not_block_remaining_failure_evidence(self):
        with project() as f:
            trial = f.add_trial()
            missing = trial['canonical_file']; (f.out / missing).unlink()
            destination, manifest = self.packet(f, failure=True)
            self.assertEqual(manifest['publication_integrity_errors'][0]['error_type'], 'FileNotFoundError')
            with ZipFile(destination) as archive:
                self.assertNotIn(WORK + '/' + missing, archive.namelist())
                self.assert_unverified(f, archive, manifest, set(f.native_bytes) - {missing})

    def test_success_mode_refuses_corruption_and_unclaimed_streams(self):
        for mutation in ('changed', 'unclaimed'):
            with self.subTest(mutation=mutation), project() as f:
                trial = f.add_trial()
                if mutation == 'changed': write(f.out, trial['canonical_file'], b'corrupt')
                else: write(f.out, 'orphan.jsonl.gz', b'partial')
                destination = f.root / 'data' / 'rejected.zip'
                with self.assertRaises(ValueError):
                    f.subject.return_packet(f.root, destination, f.trials)
                with self.assertRaises((KeyError, ValueError)):
                    f.subject.verify_return_packet(destination)

    def test_archive_creation_never_overwrites_an_existing_destination(self):
        with project() as f:
            f.add_trial()
            destination = write(f.root, 'data/existing.zip', b'preserve this existing evidence')
            with self.assertRaises(FileExistsError):
                f.subject.return_packet(f.root, destination, f.trials)
            self.assertEqual(destination.read_bytes(), b'preserve this existing evidence')

    def test_archive_verifier_detects_content_inventory_and_duplicate_tampering(self):
        for mutation in ('content', 'extra', 'missing', 'duplicate'):
            with self.subTest(mutation=mutation), project() as f:
                trial = f.add_trial()
                destination, _ = self.packet(f)
                with ZipFile(destination) as source:
                    members = [(name, source.read(name)) for name in source.namelist()]
                target = WORK + '/' + trial['canonical_file']
                tampered = f.root / 'data' / 'tampered.zip'
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', UserWarning)
                    with ZipFile(tampered, 'x', compression=ZIP_DEFLATED) as archive:
                        for name, raw in members:
                            if mutation == 'missing' and name == target: continue
                            if mutation == 'content' and name == target: raw += b'changed'
                            archive.writestr(name, raw)
                        if mutation == 'extra': archive.writestr('unlisted.bin', b'unlisted')
                        if mutation == 'duplicate': archive.writestr(target, b'duplicate')
                with self.assertRaises(ValueError): f.subject.verify_return_packet(tampered)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PacketTests))
    unchanged = all((SOURCE / name).read_bytes() == SOURCE_BYTES[name] for name in SUBJECT_FILES)
    artifact = {
        'status': 'RETURN_PACKET_BOUNDARY_TESTS_PASSED' if result.wasSuccessful() and unchanged else 'FAILED',
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'subject_source_sha256': {name: sha(SOURCE_BYTES[name]) for name in SUBJECT_FILES},
        'subject_sources_unchanged_during_tests': unchanged,
        'test_source_sha256': sha(Path(__file__).read_bytes()),
        'science_scope': SCOPE,
        'fixture': 'Temporary copies of the actual package, exact constructed migration before/after receipts, and tiny native-shaped JSONL/gzip streams.',
        'covered_rates_hz': [1000, 2000],
        'integrity_scope': 'Archive byte consistency, not authentication against an independently trusted manifest.',
    }
    if ARGS.results is not None:
        with ARGS.results.open('xb') as result_file:
            result_file.write(encoded(artifact))
    print(json.dumps(artifact, indent=2))
    raise SystemExit(0 if result.wasSuccessful() and unchanged else 1)
