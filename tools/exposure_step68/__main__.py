"""Verify this ZIP, install its exact bytes, and enter the one project runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
from zipfile import ZipFile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def install_archive(archive_path, project):
    project = Path(project).expanduser().resolve()
    require(project.is_dir(), 'Existing DanceMotion project directory required')
    destination = project / 'tools/exposure_step68'
    require(not (project / 'tools').is_symlink() and not destination.is_symlink(),
            'Symlink installation path refused; preserve it and report this result')
    with ZipFile(archive_path) as archive:
        rows = archive.infolist()
        names = set()
        for row in rows:
            name = row.filename
            path = PurePosixPath(name)
            kind = stat.S_IFMT(row.external_attr >> 16)
            require(name and not path.is_absolute() and '\\' not in name and '\0' not in name
                    and all(part not in ('', '.', '..') for part in name.split('/'))
                    and kind in (0, stat.S_IFREG) and not row.is_dir() and name not in names,
                    'Unsafe or duplicate ZIP member: ' + name)
            names.add(name)
        require({'__main__.py', 'run.py', 'SHA256SUMS.json'} <= names, 'Wrong executable ZIP package')
        payload = {name: archive.read(name) for name in names}
    manifest = json.loads(payload['SHA256SUMS.json'])
    require(isinstance(manifest, dict) and names == set(manifest) | {'SHA256SUMS.json'},
            'ZIP manifest inventory differs')
    require(all(hashlib.sha256(payload[name]).hexdigest() == expected for name, expected in manifest.items()),
            'ZIP payload hash differs')
    if destination.exists():
        require(destination.is_dir(), 'Installation path is occupied by a file')
        existing = [p for p in destination.rglob('*') if '__pycache__' not in p.parts]
        require(not any(p.is_symlink() for p in existing), 'Installed package contains a symlink')
        actual = {p.relative_to(destination).as_posix(): p for p in existing if p.is_file()}
        require(set(actual) == names and all(actual[name].read_bytes() == raw for name, raw in payload.items()),
                'Existing Step68 installation differs; preserve it and report this result')
        print('STEP68_PACKAGE_REUSED ' + str(destination), flush=True)
    else:
        destination.mkdir(parents=True, exist_ok=False)
        for name, raw in sorted(payload.items()):
            target = destination.joinpath(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(raw)
        print('STEP68_PACKAGE_INSTALLED ' + str(destination), flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, help='Existing DanceMotion project directory')
    args = parser.parse_args()
    project = Path(args.project).expanduser().resolve()
    archive = Path(sys.argv[0]).expanduser().resolve()
    require(archive.is_file(), 'Run the downloaded ZIP directly with Python')
    destination = install_archive(archive, project)
    os.execv(sys.executable, [sys.executable, '-B', str(destination / 'run.py'), '--project', str(project)])


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print('STEP68_INSTALL_STOP: ' + str(error), file=sys.stderr, flush=True)
        raise SystemExit(1)
