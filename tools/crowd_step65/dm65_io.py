"""Small create-only file boundary for the Step65 experiment."""
from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result

    def bad(value):
        raise ValueError('Nonfinite JSON constant: ' + value)

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)

    def walk(item):
        if isinstance(item, float):
            require(math.isfinite(item), 'Nonfinite JSON number')
        elif isinstance(item, dict):
            for child in item.values():
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)
    walk(value)
    return value


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def safe(root, relative, *, exists=True):
    require(isinstance(relative, str) and relative and '\\' not in relative
            and '\0' not in relative, 'Expected an ordinary project-relative path')
    parts = relative.split('/')
    require(all(part not in ('', '.', '..') for part in parts), 'Unsafe relative path: ' + relative)
    require(not Path(relative).is_absolute(), 'Absolute path refused: ' + relative)
    result = Path(root).resolve()
    for part in parts:
        result /= part
        require(not result.is_symlink(), 'Symlink refused: ' + relative)
    if exists:
        require(result.is_file(), 'Missing ordinary file: ' + relative)
    return result


def read(root, relative):
    return strict_json(safe(root, relative).read_bytes())


def publish(path, value):
    path = Path(path)
    require(not path.is_symlink(), 'Symlink publication refused')
    data = value if isinstance(value, bytes) else encoded(value)
    with path.open('xb') as stream:
        stream.write(data)


def recheck(root, files):
    for relative, expected in files.items():
        require(sha(safe(root, relative)) == expected, 'Input changed; preserve it: ' + relative)


def package_check(directory):
    manifest = read(directory, 'SHA256SUMS.json')
    actual = {path.relative_to(directory).as_posix() for path in Path(directory).rglob('*')
              if path.is_file() and '__pycache__' not in path.parts and path.name != 'SHA256SUMS.json'}
    require(actual == set(manifest), 'Step65 package inventory changed')
    recheck(directory, manifest)
    return manifest


def create_return(root, relative, paths, *, prior_files, scope):
    """Archive only declared ordinary files, including a complete payload hash list."""
    paths = sorted(set(paths))
    require('return_manifest.json' not in paths, 'Reserved manifest path')
    hashes = {name: sha(safe(root, name)) for name in paths}
    manifest = {'schema': 'dancemotion.step65.return.v1', 'files': hashes,
                'prior_files_referenced_not_duplicated': dict(prior_files),
                'scope': scope,
                'excluded': ['Native .blend bytes; their hash-bound readback reports are included.',
                             'Previously accepted captures and recordings; their hashes are retained.']}
    target = safe(root, relative, exists=False)
    with ZipFile(target, 'x', compression=ZIP_DEFLATED) as archive:
        for name in paths:
            archive.write(safe(root, name), name)
        archive.writestr('return_manifest.json', encoded(manifest))
    with ZipFile(target) as archive:
        require(archive.testzip() is None, 'Return ZIP CRC check failed')
        require(set(archive.namelist()) == set(paths) | {'return_manifest.json'}, 'Return inventory mismatch')
        for name, expected in hashes.items():
            require(digest(archive.read(name)) == expected, 'Return file differs: ' + name)
    recheck(root, hashes)
    return target


def execute(root, args, log_path):
    """Stream the native program's real progress while preserving its exact log."""
    command = [str(value) for value in args]
    print('STEP65_EXECUTE ' + ' '.join(command), flush=True)
    env = dict(os.environ)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    started = time.monotonic()
    with log_path.open('xb') as log:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            require(process.stdout is not None, 'Subprocess stdout unavailable')
            for line in iter(process.stdout.readline, b''):
                log.write(line)
                log.flush()
                print(line.decode('utf-8', errors='replace'), end='', flush=True)
            code = process.wait()
        except BaseException:
            # Own the lifecycle of this new command only. Finish stopping it
            # before the outer handler archives files it could still be writing.
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=10)
            raise
        finally:
            if process.stdout is not None:
                process.stdout.close()
    require(code == 0, 'Command exited with code ' + str(code) + '; see ' + str(log_path))
    return {'command': command, 'returncode': code, 'elapsed_seconds': time.monotonic() - started,
            'log': log_path.relative_to(root).as_posix(), 'log_sha256': sha(log_path)}

