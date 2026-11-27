"""Install the validated ZIP into a new isolated run, then execute it."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import traceback
from zipfile import ZipFile

sys.dont_write_bytecode = True
from archive_run import create_archive, verify_archive
from dm72_io import encoded, package_check, publish, require, validate_archive


def install(archive, output):
    manifest = validate_archive(archive)
    output = Path(os.path.abspath(Path(output).expanduser()))
    for p in reversed((output, *output.parents)):
        require(not p.is_symlink(), 'Symlink output path refused: ' + str(p))
    require(not output.exists(), 'Keep the existing run and choose a new --output: ' + str(output))
    for suffix in ('_full.zip', '_failure_full.zip'):
        require(not (output.parent / (output.name + suffix)).exists(), 'An archive for this run already exists')
        require(not (output.parent / (output.name + suffix + '.sha256')).exists(), 'An archive checksum for this run already exists')
    output.mkdir(parents=True, exist_ok=False)
    try:
        with ZipFile(archive) as source:
            for name in sorted(set(manifest) | {'SHA256SUMS.json'}):
                target = output / name
                target.parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                with source.open(name) as src, target.open('xb') as dst:
                    for block in iter(lambda: src.read(1024 * 1024), b''):
                        h.update(block)
                        dst.write(block)
                if name in manifest:
                    require(h.hexdigest() == manifest[name], 'Source ZIP changed during extraction')
        package_check(output)
    except BaseException as error:
        try:
            results = output / 'results'
            results.mkdir(exist_ok=True)
            publish(results / 'installation_failure.json', {
                'status': 'STEP72_INSTALLATION_FAILED', 'error': str(error),
                'traceback': traceback.format_exc(), 'partial_files_preserved': True,
            })
            receipt = create_archive(output, output.parent / (output.name + '_failure_full.zip'))
            print('STEP72_FAILURE_ARCHIVE ' + encoded(receipt).decode().strip(), flush=True)
        except BaseException as secondary:
            print('STEP72_INSTALLATION_EVIDENCE ' + str(output) + ': ' + str(secondary), flush=True)
        raise
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest='action', required=True)
    run = actions.add_parser('run', help='Install into a new run directory and execute the frozen comparison')
    run.add_argument('--output', required=True)
    run.add_argument('--device', required=True, choices=('cpu', 'cuda:0'))
    run.add_argument('--blender', help='Optional exact Blender 5.0.1 executable; otherwise PATH or pinned private runtime')
    verify = actions.add_parser('verify', help='Verify every file in a copied full return ZIP')
    verify.add_argument('archive', type=Path)
    backup = actions.add_parser('archive', help='Create a full backup of a stopped, quiescent run')
    backup.add_argument('--run', required=True, type=Path)
    backup.add_argument('--archive', required=True, type=Path)
    args = p.parse_args()
    if args.action == 'verify':
        print(encoded(verify_archive(args.archive)).decode().strip(), flush=True)
        return
    if args.action == 'archive':
        print(encoded(create_archive(args.run, args.archive)).decode().strip(), flush=True)
        return
    archive = Path(sys.argv[0]).resolve()
    require(archive.is_file(), 'Run the downloaded ZIP with Python')
    output = install(archive, args.output)
    print('STEP72_BUNDLE_INSTALLED ' + str(output), flush=True)
    cmd = [sys.executable, '-B', str(output / 'run.py'), '--device', args.device]
    if args.blender:
        cmd += ['--blender', args.blender]
    os.execv(sys.executable, cmd)


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print('STEP72_INSTALL_STOP ' + str(error), file=sys.stderr, flush=True)
        raise SystemExit(130 if isinstance(error, KeyboardInterrupt) else 1)
