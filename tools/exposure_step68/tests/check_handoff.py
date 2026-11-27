"""Exercise actual Step68 ZIP stops and failure-file publication, without engines."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def require(value, message):
    if not value:
        raise AssertionError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode()


def execute_shape(raw):
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'execute')
    class NormalizeLabels(ast.NodeTransformer):
        def visit_Constant(self, value):
            if isinstance(value.value, str):
                value.value = value.value.replace('STEP68_', 'STEP67_')
            return value
    return ast.dump(NormalizeLabels().visit(node), include_attributes=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, default=HERE.parent / 'step68_package')
    parser.add_argument('--project', type=Path, default=HERE.parent / 'step68_test_project')
    parser.add_argument('--previous-release', type=Path,
                        default=HERE.parents[1] / 'artifacts/DanceMotion-Step67-New-Motion-Capture.zip')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    package, original = args.package.resolve(), args.project.resolve()
    output = args.output.resolve()
    require(not args.output.is_symlink() and not output.exists()
            and not output.is_relative_to(package) and not output.is_relative_to(original),
            'Output must be new and outside immutable package/project')
    payload = {p.relative_to(package).as_posix(): p.read_bytes() for p in package.rglob('*')
               if p.is_file() and '__pycache__' not in p.parts and p.relative_to(package).as_posix() != 'SHA256SUMS.json'}
    manifest = {name: digest(raw) for name, raw in payload.items()}
    # Only the local candidate's manifest is assembled here. Root owns the final
    # release manifest, README, and validation-evidence additions.
    payload['SHA256SUMS.json'] = encoded(manifest)
    cp = json.loads(payload['checkpoint.json'])
    require(not any((original / rel).exists() for rel in cp['native_files']),
            'Test requires genuinely absent native files; no placeholder is used')
    require(all(sha(original / rel) == expected for rel, expected in cp['files'].items()),
            'The authentic input copy does not match its checkpoint')
    source_names = ('__main__.py', 'run.py', 'dm68_common.py', 'dm68_io.py',
                    'dm68_native.py', 'dm68_verify.py', 'dm68_catalog.py', 'dm68_review.py',
                    'checkpoint.json', 'design.json')
    tested = {name: digest(payload[name]) for name in source_names}
    with ZipFile(args.previous_release) as previous:
        old_run = previous.read('run.py')
    require(execute_shape(old_run) == execute_shape(payload['run.py']),
            'Child execute() differs beyond Step67/Step68 diagnostic labels')
    result = {'schema': 'dancemotion.step68.handoff_boundary_checks.v1',
              'tested_source_sha256': tested, 'test_source_sha256': sha(Path(__file__)),
              'previous_runner_sha256': digest(old_run),
              'execute_ast_equal_except_step_labels': True,
              'native_execution': False, 'placeholder_native_files': False,
              'successful_measurement_claimed': False, 'source_migration_performed': False}
    with tempfile.TemporaryDirectory(prefix='dm68-actual-zip-check-') as temp:
        base = Path(temp)
        archive_path = base / 'candidate.zip'
        with ZipFile(archive_path, 'x', compression=ZIP_DEFLATED) as archive:
            for name, raw in sorted(payload.items()):
                archive.writestr(name, raw)
        result['tested_candidate_zip_sha256'] = sha(archive_path)
        root = base / 'project'
        root.mkdir()
        for relative in cp['files']:
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original / relative, destination)
        require(not any((root / name).exists() for name in cp['native_files']), 'Native file unexpectedly copied')
        checkpoint_before = {name: sha(root / name) for name in cp['files']}
        empty_path = base / 'no_engine_path'
        empty_path.mkdir()
        def launch():
            child = subprocess.run([sys.executable, '-B', str(archive_path), '--project', str(root)],
                capture_output=True, text=True, timeout=45,
                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PATH': str(empty_path)})
            text = child.stdout + child.stderr
            require(child.returncode == 1 and 'STEP68_PREFLIGHT_STOP no_new_measurement_outputs_created' in text,
                    'Expected clear preflight stop: ' + text)
            require('NEW_MOTION_SURFACE_EXPOSURE_VERIFIED' not in text, 'False success marker')
            return text
        first = launch()
        require('STEP68_PACKAGE_INSTALLED' in first and 'Missing ordinary file: scenes/physics_step67_' in first
                and '.blend' in first, 'Missing-native stop is not explicit: ' + first)
        require(not (root / 'data/exposure_step68').exists() and not (root / 'renders/exposure_step68').exists()
                and not (root / 'data/exposure_step68_return.zip').exists(), 'Preflight created measurement outputs')
        require({name: sha(root / name) for name in cp['files']} == checkpoint_before, 'Source changed on missing-native stop')
        installed = root / 'tools/exposure_step68'
        require({p.relative_to(installed).as_posix() for p in installed.rglob('*') if p.is_file()} == set(payload)
                and all((installed / name).read_bytes() == raw for name, raw in payload.items()), 'Installed ZIP payload differs')

        changed = 'src/body_geometry.py'
        original_bytes = (root / changed).read_bytes()
        edited = original_bytes + b'\n# Constructed local-edit rejection test; not a source change.\n'
        (root / changed).write_bytes(edited)
        second = launch()
        require('STEP68_PACKAGE_REUSED' in second and 'Input changed; preserve it: ' + changed in second,
                'Source mutation did not cause the expected stop: ' + second)
        require((root / changed).read_bytes() == edited and not (root / 'data/exposure_step68').exists(),
                'Source rejection changed the edit or wrote output')
        require(all(sha(root / rel) == h for rel, h in checkpoint_before.items() if rel != changed), 'Another source changed')
        (root / changed).write_bytes(original_bytes)

        work = root / 'data/exposure_step68'
        (work / 'synchronous').mkdir(parents=True)
        partial = {
            'data/exposure_step68/synchronous/evidence_000001.json': b'{"constructed_partial_fixture":',
            'data/exposure_step68/synchronous/meshes_000001.json.gz': b'\x1f\x8bTRUNCATED TEST BYTES',
            'data/exposure_step68/synchronous/native_measurement.log': b'constructed interrupted output\n',
        }
        for rel, raw in partial.items():
            (root / rel).write_bytes(raw)
        third = launch()
        require('Step68 output exists; preserve it' in third, 'Owned partial output was not protected: ' + third)
        require(all((root / rel).read_bytes() == raw for rel, raw in partial.items()), 'Existing partial evidence changed')
        sys.path.insert(0, str(installed))
        runner = importlib.import_module('run')
        require(Path(runner.__file__).resolve() == installed / 'run.py', 'Wrong collector imported')
        try:
            raise OSError('constructed publication-boundary failure; no native child executed')
        except OSError as error:
            runner.publish(work / 'failure.json', {'status': 'STEP68_FAILED', 'error': str(error),
                'test_fixture': True, 'partial_outputs_preserved': True, 'native_measurement_verified': False})
        paths = runner.collect_paths(root)
        returned = runner.create_return(root, runner.FAILURE_RETURN, paths,
            prior_files={**cp['files'], **cp['native_files']},
            scope='Constructed failure-publication mechanics only; no native extraction or success claim.')
        with ZipFile(returned) as archive:
            require(archive.testzip() is None, 'Failure archive CRC failed')
            names = archive.namelist()
            require(len(names) == len(set(names)) and set(names) == set(paths) | {'return_manifest.json'}, 'Failure inventory differs')
            returned_manifest = json.loads(archive.read('return_manifest.json'))
            require(all(digest(archive.read(name)) == expected for name, expected in returned_manifest['files'].items()), 'Failure hash mismatch')
            require(all(archive.read(rel) == raw for rel, raw in partial.items()), 'Truncated bytes not preserved')
            require('data/exposure_step68/report.json' not in names and not any(n.endswith('/measurements.json') for n in names), 'Constructed failure claimed native success')
        preserved_archive = returned.read_bytes()
        try:
            runner.create_return(root, runner.FAILURE_RETURN, paths, prior_files={}, scope='Must refuse overwrite')
        except FileExistsError:
            pass
        else:
            raise AssertionError('Return archive overwrite was allowed')
        require(returned.read_bytes() == preserved_archive, 'Existing return archive changed')
        require({name: sha(root / name) for name in cp['files']} == checkpoint_before, 'Source files changed')
        result.update(passed=True, exact_package_install=True, ordinary_checkpoint_inputs_unchanged=len(cp['files']),
            genuinely_missing_native_files=len(cp['native_files']), missing_native_stop=first,
            source_mutation_rejected_and_preserved=True, occupied_output_rejected_and_preserved=True,
            failure_payload_files=len(paths), truncated_failure_files_preserved=len(partial),
            failure_archive_crc_inventory_hashes_verified=True, return_overwrite_rejected=True,
            source_mutation_stop=second, occupied_output_stop=third,
            scope='Actual executable ZIP installation and clean missing-original-.blend stop using authentic input bytes. Actual source-edit and occupied-output rejection. Actual collector/writer with clearly constructed partial failure bytes. No engine or native result is simulated; child ownership is unchanged from the previously tested Step67 function except diagnostic labels.')
    require(all(sha(package / name) == h for name, h in tested.items()), 'A tested production source changed during checks')
    require(all(sha(original / rel) == expected for rel, expected in cp['files'].items()), 'Reference input changed during checks')
    result['tested_sources_and_reference_inputs_unchanged'] = True
    with output.open('xb') as stream:
        stream.write(encoded(result))
    print(json.dumps({'passed': True, 'output': str(output), 'sha256': sha(output),
                      'checkpoint_files': len(cp['files']), 'native_execution': False}, sort_keys=True))


if __name__ == '__main__':
    main()
