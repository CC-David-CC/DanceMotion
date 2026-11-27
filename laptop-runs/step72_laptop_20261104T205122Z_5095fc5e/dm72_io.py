"""Immutable input inventory and create-only outputs for the coverage experiment."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from zipfile import ZipFile


CASES = ('synchronous', 'cross_phase', 'left', 'right')
REQUIRED = {
    '__main__.py', 'run.py', 'dm72_io.py', 'archive_run.py',
    'dm72_runtime.py', 'dm72_render_probe.py', 'dm72_native_verify.py', 'dm72_capture.py', 'dm72_dataset.py',
    'dm72_selection.py', 'dm72_learning.py', 'dm72_worker.py',
    'dm72_verify.py', 'dm72_review.py', 'experiment.json', 'selection.json',
    'validation.json', 'README.md', 'reference/results/final.pt',
    'reference/input/experiment.json', 'reference/input/sensors.json',
    'reference/input/targets.json', 'reference/input/provenance.json',
}
GENERATED_DIRECTORIES = ('results/', 'project/data/step72_work/', 'project/renders/') + tuple(
    f'project/data/capture_step72_{case}_{view}/'
    for case in CASES for view in ('fixed', 'moving'))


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
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    def finite(value):
        if isinstance(value, float):
            require(math.isfinite(value), 'Nonfinite JSON number')
        elif isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, list):
            for item in value:
                finite(item)
    finite(result)
    return result


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def relative(name):
    require(isinstance(name, str) and name and '\\' not in name and '\0' not in name,
            'Expected an ordinary relative path')
    p = PurePosixPath(name)
    require(not p.is_absolute() and str(p) == name
            and all(part not in ('', '.', '..') for part in name.split('/')),
            'Unsafe relative path: ' + name)
    return name


def ordinary(root, name):
    p = Path(root)
    require(not p.is_symlink(), 'Symlink root refused')
    for part in relative(name).split('/'):
        p /= part
        require(not p.is_symlink(), 'Symlink path refused: ' + name)
    require(p.is_file(), 'Missing ordinary file: ' + str(p))
    return p


def read(root, name):
    return strict_json(ordinary(root, name).read_bytes())


def publish(path, value):
    path = Path(path)
    require(not path.is_symlink(), 'Symlink output refused')
    raw = value if isinstance(value, bytes) else encoded(value)
    fd, temporary_name = tempfile.mkstemp(prefix='.dm72-', dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.link(temporary, path, follow_symlinks=False)
    finally:
        temporary.unlink(missing_ok=True)


def files_under(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), 'Ordinary directory required')
    files = {}
    for folder, directories, filenames in os.walk(root, followlinks=False):
        for name in directories:
            require(not (Path(folder) / name).is_symlink(), 'Symlink directory refused')
        for name in filenames:
            p = Path(folder) / name
            require(not p.is_symlink() and stat.S_ISREG(p.stat().st_mode), 'Nonordinary file refused')
            files[relative(p.relative_to(root).as_posix())] = p
    return dict(sorted(files.items()))


def is_generated(name):
    return name == 'dataset.json' or name.startswith(GENERATED_DIRECTORIES)


def validate_manifest(manifest):
    require(isinstance(manifest, dict) and REQUIRED <= set(manifest), 'Incomplete Step72 package')
    for name, digest in manifest.items():
        relative(name)
        require(name != 'SHA256SUMS.json' and not is_generated(name), 'Output path in immutable input manifest')
        require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), 'Invalid SHA256')
        require(not any(str(p) in manifest for p in PurePosixPath(name).parents if str(p) != '.'),
                'File/directory collision')


def package_check(root):
    manifest = read(root, 'SHA256SUMS.json')
    validate_manifest(manifest)
    inventory = files_under(root)
    immutable = {n: p for n, p in inventory.items() if not is_generated(n)}
    require(set(immutable) == set(manifest) | {'SHA256SUMS.json'}, 'Immutable input inventory changed')
    actual = {n: sha(immutable[n]) for n in manifest}
    require(actual == manifest, 'Immutable source, scene, code, or checkpoint changed')
    return {'manifest_sha256': sha(Path(root) / 'SHA256SUMS.json'), 'files_sha256': actual}


def validate_archive(archive_path):
    """Validate before extraction without holding native scene files in memory."""
    with ZipFile(archive_path) as archive:
        names = set()
        for entry in archive.infolist():
            name = relative(entry.filename)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            require(name not in names and not entry.is_dir() and kind in (0, stat.S_IFREG),
                    'Duplicate or nonordinary ZIP entry')
            names.add(name)
        require('SHA256SUMS.json' in names, 'ZIP manifest missing')
        manifest = strict_json(archive.read('SHA256SUMS.json'))
        validate_manifest(manifest)
        require(names == set(manifest) | {'SHA256SUMS.json'}, 'ZIP inventory differs')
        for name, expected in manifest.items():
            h = hashlib.sha256()
            with archive.open(name) as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(block)
            require(h.hexdigest() == expected, 'ZIP member hash differs: ' + name)
    return manifest
