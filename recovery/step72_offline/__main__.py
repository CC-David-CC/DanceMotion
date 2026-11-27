"""Install the offline Step72 recovery beside the existing project and start it."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True


def install(archive: Path, destination: Path) -> Path:
    """Verify every payload before installing into a new directory."""
    with ZipFile(archive) as source:
        members = source.infolist()
        names = [entry.filename for entry in members]
        if len(names) != len(set(names)):
            raise RuntimeError('Duplicate recovery archive member')
        for entry in members:
            name = PurePosixPath(entry.filename)
            if (entry.is_dir() or name.is_absolute() or '\\' in entry.filename
                    or name.as_posix() != entry.filename
                    or any(part in ('', '.', '..') for part in entry.filename.split('/'))
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise RuntimeError('Invalid recovery archive member: ' + entry.filename)
        manifest = json.loads(source.read('SHA256SUMS.json'))
        if set(names) != set(manifest) | {'SHA256SUMS.json'}:
            raise RuntimeError('Recovery archive inventory differs from its manifest')
        for name, expected in manifest.items():
            digest = hashlib.sha256()
            with source.open(name) as incoming:
                for block in iter(lambda: incoming.read(1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise RuntimeError('Recovery archive checksum mismatch: ' + name)
        destination = destination.expanduser().absolute()
        if destination.exists() or destination.is_symlink():
            raise RuntimeError('Recovery directory already exists; preserve it: ' + str(destination))
        destination.mkdir(parents=True, exist_ok=False)
        for name in sorted(names):
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(name) as incoming, target.open('xb') as outgoing:
                for block in iter(lambda: incoming.read(1024 * 1024), b''):
                    outgoing.write(block)
    return destination


def main() -> int:
    if sys.argv[1:] == ['--help']:
        print('Run this ZIP with python3 on codiserver. It installs into a new')
        print('~/Projects/DanceMotion/recovery/step72_offline directory, then stages')
        print('the local portable Blender runtime and corrected Step72 experiment on llm-60.')
        print('No Blender download or scientific parameter change is performed.')
        return 0
    if len(sys.argv) != 1:
        raise RuntimeError('This recovery has no command-line options other than --help')
    archive = Path(sys.argv[0]).resolve(strict=True)
    destination = Path.home() / 'Projects/DanceMotion/recovery/step72_offline'
    installed = install(archive, destination)
    print('STEP72_OFFLINE_RECOVERY_INSTALLED ' + str(installed), flush=True)
    os.execv(sys.executable, [sys.executable, '-B', str(installed / 'recover.py')])
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as error:
        print('STEP72_OFFLINE_RECOVERY_STOP ' + str(error), file=sys.stderr, flush=True)
        raise SystemExit(130 if isinstance(error, KeyboardInterrupt) else 1)
