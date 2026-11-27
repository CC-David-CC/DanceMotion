"""Additive sequence workflow. A stop preserves diagnostics and partial evidence."""
from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from zipfile import ZipFile, ZIP_DEFLATED
from dm61_common import *


def call(root, argv):
    print('STEP61_EXECUTE ' + ' '.join(map(str, argv)), flush=True)
    subprocess.run(list(map(str, argv)), cwd=root, check=True)


def failure(root, error, owned):
    doc = {'status':'STEP61_EXECUTION_FAILED' if owned else 'STEP61_PREFLIGHT_FAILED',
           'error_type':type(error).__name__, 'error':str(error), 'traceback':traceback.format_exc(),
           'partial_outputs_preserved':True}
    try:
        if owned:
            p = safe(root, WORK + '/failure.json', False); publish(p, doc)
        else:
            directory = safe(root, 'data', False)
            fd, name = tempfile.mkstemp(prefix='occlusion_step61_preflight_failure.', suffix='.json', dir=directory)
            p = Path(name)
            with os.fdopen(fd, 'wb') as f: f.write(encoded(doc))
        print('STEP61_FAILURE_REPORT ' + str(p), flush=True)
    except Exception as report_error:
        print('STEP61_DIAGNOSTIC_WRITE_FAILED ' + str(report_error) + '; original error retained in log', file=sys.stderr, flush=True)


def return_packet(root):
    report = read(root, WORK + '/report.json')
    require(report.get('status') == 'CROSS_PERSON_OCCLUSION_SEQUENCE_VERIFIED', 'Completed verification required')
    checkpoint(root); files = {}
    for folder in (WORK, VIEW, 'data/' + CAPTURE, 'renders/' + CAPTURE):
        for p in safe(root, folder, False).rglob('*'):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                require('failure' not in p.name, 'Cannot bundle failed output as success')
                files[rel] = sha(safe(root, rel))
    for rel, h in report['output_sha256'].items():
        require(files.get(rel) == h, 'Verified output changed before packaging')
    with ZipFile(safe(root, RETURN, False), 'x', compression=ZIP_DEFLATED) as z:
        for rel, h in sorted(files.items()):
            raw = safe(root, rel).read_bytes(); require(digest(raw) == h, 'Changed during packaging')
            z.writestr(rel, raw)
        z.writestr('return_manifest.json', encoded({'schema':'dancemotion.return_manifest.v1','files':files,
            'prior_files_referenced_not_duplicated':read(HERE, 'checkpoint.json')['files']}))
    with ZipFile(safe(root, RETURN)) as z:
        require(z.testzip() is None and set(z.namelist()) == set(files) | {'return_manifest.json'}, 'Return inventory/integrity failure')
        require(all(digest(z.read(rel)) == h for rel,h in files.items()), 'ZIP differs from outputs')
    checkpoint(root)


def run(root):
    guard(root)  # Never write failure artifacts into an occupied accepted run.
    owned = False
    try:
        package_check(); checkpoint(root)
        modules = bind(root); data = accepted(root, modules)
        blender = shutil.which('blender'); require(blender is not None, 'Use the installed Blender executable')
        require('Blender 5.0.1' in subprocess.check_output([blender, '--version'], text=True), 'Use accepted Blender 5.0.1')
        print('STEP61_ACCEPTED_INPUTS_VERIFIED source_replacements=0', flush=True)
        call(root, [sys.executable, '-B', HERE / 'test_step61.py', '--project', root])
        guard(root)
        safe(root, WORK, False).mkdir(parents=True, exist_ok=False); owned = True
        safe(root, VIEW, False).mkdir(parents=True, exist_ok=False)
        publish(safe(root, WORK + '/plan.json', False), plan(root))
        publish(safe(root, SCHEDULE, False), work_request(root))
        print('STEP61_REUSE_READY fixed_images=100 occlusion_images=3 missing_images=22', flush=True)
        call(root, [blender, '--factory-startup', '--disable-autoexec', '-b', '-t', '2', '--python-exit-code', '1',
                    '--python', 'tools/capture_step40/capture.py', '--', '--project', root,
                    '--inspection-report', INSPECTION, '--output-name', CAPTURE, '--schedule', SCHEDULE,
                    '--camera-request', REQUEST])
        call(root, [sys.executable, '-B', 'tools/capture_step40/verify.py', '--project', root, '--output-name', CAPTURE])
        from dm61_capture import verify_batch
        from dm61_measure import measure
        ann, _ = verify_batch(root, modules, data)
        measure(root, data, modules, ann)
        call(root, [sys.executable, '-B', HERE / 'dm61_verify.py', '--project', root])
        return_packet(root)
        print('STEP61_RETURN_PACKAGE_CREATED ' + str(root / RETURN), flush=True)
        print('Open ' + str(root / VIEW / 'index.html') + '; sampled exposure, not learned tracking or fusion.', flush=True)
    except BaseException as error:
        failure(root, error, owned)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); a = p.parse_args()
    try: run(Path(a.project).expanduser().resolve())
    except BaseException as e:
        print('STEP61_STOP: ' + str(e), file=sys.stderr, flush=True)
        raise
