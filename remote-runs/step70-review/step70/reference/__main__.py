"""Install this exact standalone bundle into a new directory, then run it."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import traceback

sys.dont_write_bytecode = True
from dm69_io import archive_payload, create_return, normalize_device, package_check, publish, require


def new_directory_path(value):
    raw = Path(value).expanduser()
    path = Path(os.path.abspath(raw))
    for ancestor in reversed((path, *path.parents)):
        require(not ancestor.is_symlink(), 'Symlink output path refused: ' + str(ancestor))
    require(not path.exists(), 'Output directory already exists; preserve it and choose a new --output path: ' + str(path))
    return path


def install_archive(archive, output):
    payload = archive_payload(archive)
    destination = new_directory_path(output)
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for name, raw in payload.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            publish(target, raw)
        package_check(destination)
    except BaseException as error:
        try:
            results = destination / 'results'
            results.mkdir(exist_ok=False)
            publish(results / 'installation_failure.json', {
                'schema': 'dancemotion.step69.installation_failure.v1', 'status': 'STEP69_INSTALLATION_FAILED',
                'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc(),
                'partial_files_preserved': True, 'training_started': False,
            })
            archive = create_return(destination, successful=False, status='STEP69_INSTALLATION_FAILED')
            print('STEP69_FAILURE_RETURN_PACKAGE_CREATED ' + str(archive), flush=True)
        except BaseException as secondary:
            print('STEP69_INSTALLATION_EVIDENCE_DIRECTORY ' + str(destination), file=sys.stderr, flush=True)
            print('STEP69_FAILURE_PACKAGING_ERROR ' + type(secondary).__name__ + ': ' + str(secondary), file=sys.stderr, flush=True)
        raise
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='New standalone run directory; existing paths are preserved')
    parser.add_argument('--device', required=True, help='cuda:0 (cuda is an alias) or explicitly cpu; no automatic fallback')
    args = parser.parse_args()
    device = normalize_device(args.device)
    archive = Path(sys.argv[0]).expanduser().resolve()
    require(archive.is_file(), 'Run the downloaded ZIP directly with the intended Python interpreter')
    destination = install_archive(archive, args.output)
    print('STEP69_BUNDLE_INSTALLED ' + str(destination), flush=True)
    os.execv(sys.executable, [sys.executable, '-B', str(destination / 'run.py'), '--device', device])


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print('STEP69_INSTALL_STOP ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        raise SystemExit(130 if isinstance(error, KeyboardInterrupt) else 1)
