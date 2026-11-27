"""Verify and install the laptop launcher, then attach to its one saved job."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tempfile
from zipfile import ZipFile

sys.dont_write_bytecode = True


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


def ordinary(path):
    path = Path(os.path.abspath(path))
    for parent in reversed((path, *path.parents)):
        require(not parent.is_symlink(), 'Symlink installation path refused: ' + str(parent))
    return path


def install(archive, parent):
    with ZipFile(archive) as source:
        entries = source.infolist()
        names = [entry.filename for entry in entries]
        require(len(names) == len(set(names)), 'Duplicate launcher ZIP entry')
        for entry in entries:
            name = PurePosixPath(entry.filename)
            require(not entry.is_dir() and not name.is_absolute()
                    and name.as_posix() == entry.filename and '\\' not in entry.filename
                    and '\0' not in entry.filename
                    and all(p not in ('', '.', '..') for p in entry.filename.split('/'))
                    and stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG),
                    'Nonordinary launcher ZIP entry: ' + entry.filename)
        raw = source.read('SHA256SUMS.json')
        manifest = json.loads(raw)
        require(isinstance(manifest, dict)
                and set(names) == set(manifest) | {'SHA256SUMS.json'},
                'Launcher ZIP inventory differs from manifest')
        for name, expected in manifest.items():
            with source.open(name) as stream:
                require(digest(stream) == expected, 'Launcher ZIP checksum differs: ' + name)
        parent = ordinary(parent)
        parent.mkdir(parents=True, exist_ok=True)
        destination = ordinary(parent / ('step72_laptop_' + hashlib.sha256(raw).hexdigest()[:16]))
        with (parent / 'step72_laptop_install.lock').open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not destination.exists():
                temporary = Path(tempfile.mkdtemp(prefix='.step72-install-', dir=parent))
                for name in names:
                    target = temporary / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(name) as incoming, target.open('xb') as outgoing:
                        for block in iter(lambda: incoming.read(1024 * 1024), b''):
                            outgoing.write(block)
                os.rename(temporary, destination)
            require(destination.is_dir(), 'Launcher installation is not a directory')
            for name, expected in manifest.items():
                target = ordinary(destination / name)
                require(target.is_file(), 'Installed launcher file is missing: ' + str(target))
                with target.open('rb') as stream:
                    require(digest(stream) == expected, 'Installed launcher file changed: ' + str(target))
            require((destination / 'SHA256SUMS.json').read_bytes() == raw,
                    'Installed launcher manifest differs')
    return destination


def main():
    if sys.argv[1:] == ['--help']:
        print('Run this ZIP on codiserver / your Linux laptop with python3 -B.')
        print('It uses installed Blender 5.0.1 locally, trains and evaluates on llm-60,')
        print('and returns a verified complete ZIP to ~/Projects/DanceMotion/remote-runs/.')
        print('Keep this command open for automatic copyback. Run the SAME ZIP again')
        print('to reconnect to its saved job or redisplay the already returned ZIP.')
        return 0
    require(len(sys.argv) == 1, 'No options are needed. Use --help for the workflow.')
    require(sys.platform.startswith('linux') and sys.version_info >= (3, 10),
            'Use Python 3.10 or later on the Linux laptop/codiserver')
    installed = install(Path(sys.argv[0]).resolve(strict=True),
                        Path.home() / 'Projects/DanceMotion/launchers')
    print('STEP72_LAPTOP_LAUNCHER ' + str(installed), flush=True)
    os.execv(sys.executable, [sys.executable, '-B', str(installed / 'launch.py')])


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as error:
        print('STEP72_LAPTOP_STOP ' + str(error), file=sys.stderr, flush=True)
        raise SystemExit(130 if isinstance(error, KeyboardInterrupt) else 1)
