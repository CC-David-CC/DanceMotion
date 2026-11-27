"""Ordinary files, immutable bundle hashes and create-only Step69 publication."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


SUCCESS_RETURN = 'learning_step69_return.zip'
FAILURE_RETURN = 'learning_step69_failure_return.zip'
RESERVED = {SUCCESS_RETURN, FAILURE_RETURN, 'return_manifest.json'}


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

    def walk(value):
        if isinstance(value, float):
            require(math.isfinite(value), 'Nonfinite JSON number')
        elif isinstance(value, dict):
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(result)
    return result


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def relative(name):
    require(isinstance(name, str) and name and '\\' not in name and '\0' not in name,
            'Expected an ordinary relative file path')
    require(not PurePosixPath(name).is_absolute() and str(PurePosixPath(name)) == name
            and all(part not in ('', '.', '..') for part in name.split('/')),
            'Unsafe relative file path: ' + name)
    return name


def ordinary(root, name, *, exists=True):
    path = Path(root)
    for part in relative(name).split('/'):
        path /= part
        require(not path.is_symlink(), 'Symlink refused: ' + name)
    if exists:
        require(path.is_file(), 'Missing ordinary file: ' + str(path))
    return path


def read(root, name):
    return strict_json(ordinary(root, name).read_bytes())


def publish(path, value):
    """Publish complete bytes atomically without replacing any existing file."""
    path = Path(path)
    require(not path.is_symlink(), 'Symlink output refused: ' + str(path))
    raw = value if isinstance(value, bytes) else encoded(value)
    descriptor, temporary = tempfile.mkstemp(prefix='.step69-publish-', dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path, follow_symlinks=False)
    finally:
        temporary.unlink(missing_ok=True)


def files_under(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), 'Ordinary directory required: ' + str(root))
    result = {}
    for folder, directories, filenames in os.walk(root, followlinks=False):
        for name in directories:
            require(not (Path(folder) / name).is_symlink(), 'Symlink directory refused')
        for name in filenames:
            path = Path(folder) / name
            require(not path.is_symlink() and stat.S_ISREG(path.stat().st_mode), 'Nonordinary file refused: ' + str(path))
            result[path.relative_to(root).as_posix()] = path
    return dict(sorted(result.items()))


def validate_manifest(manifest):
    require(isinstance(manifest, dict) and manifest, 'Nonempty file-hash manifest required')
    for name, expected in manifest.items():
        relative(name)
        require(name != 'SHA256SUMS.json' and name not in RESERVED
                and not name.startswith('results/'), 'Reserved package path: ' + name)
        require(isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected), 'Invalid SHA-256: ' + name)
    require({'__main__.py', 'run.py', 'dm69_io.py', 'dm69_train.py', 'dm69_verify.py', 'dm69_review.py', 'validation.json',
             'input/experiment.json', 'input/sensors.json', 'input/targets.json', 'input/provenance.json'} <= set(manifest),
            'Incomplete Step69 learning package')


def package_check(root):
    manifest = read(root, 'SHA256SUMS.json')
    validate_manifest(manifest)
    actual = {name: path for name, path in files_under(root).items()
              if not name.startswith('results/') and name not in (SUCCESS_RETURN, FAILURE_RETURN)}
    require(set(actual) == set(manifest) | {'SHA256SUMS.json'}, 'Immutable package inventory changed')
    observed = {name: sha(actual[name]) for name in sorted(manifest)}
    require(observed == manifest, 'Immutable package/input bytes changed; preserve this run')
    return {'manifest_sha256': sha(actual['SHA256SUMS.json']), 'files_sha256': observed}


def archive_payload(archive_path):
    with ZipFile(archive_path) as archive:
        names = set()
        for entry in archive.infolist():
            name = relative(entry.filename)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            require(name not in names and not entry.is_dir() and kind in (0, stat.S_IFREG),
                    'Duplicate or nonordinary ZIP entry: ' + name)
            names.add(name)
        require('SHA256SUMS.json' in names, 'ZIP has no file-hash manifest')
        require(archive.testzip() is None, 'ZIP CRC check failed')
        manifest = strict_json(archive.read('SHA256SUMS.json'))
        validate_manifest(manifest)
        require(names == set(manifest) | {'SHA256SUMS.json'}, 'ZIP manifest inventory differs')
        payload = {name: archive.read(name) for name in sorted(names)}
    for name, expected in manifest.items():
        require(digest(payload[name]) == expected, 'ZIP payload hash differs: ' + name)
    return payload


def normalize_device(value):
    if value == 'cuda':
        return 'cuda:0'
    require(value in ('cpu', 'cuda:0'),
            'Choose --device cpu or --device cuda:0; this diagnostic supports the first visible CUDA device only')
    return value


def omission_reason(name):
    if name.startswith('input/images/'):
        return 'Original PNG payload is omitted; its current local hash, size and path are recorded for comparison with the issued learning bundle.'
    if name.startswith('input/source_annotations/'):
        return 'Original annotation payload is omitted; its current local hash, size and path are recorded for comparison with the issued learning bundle.'
    if name in ('results/midpoint.pt', 'results/reference_next.pt'):
        return 'Intermediate checkpoint remains local; the final checkpoint and resume-comparison reports are returned.'
    return None


def create_return(root, *, successful, status):
    """Preserve raw partial files too; malformed JSON is evidence, not a filter."""
    root = Path(root)
    target = root / (SUCCESS_RETURN if successful else FAILURE_RETURN)
    require(not target.exists() and not target.is_symlink(), 'Return archive already exists; preserve it: ' + str(target))
    paths = {name: path for name, path in files_under(root).items() if name not in RESERVED}
    included, omitted = {}, {}
    for name, path in paths.items():
        entry = {'sha256': sha(path), 'bytes': path.stat().st_size}
        reason = omission_reason(name)
        if reason:
            omitted[name] = {**entry, 'local_path': str(path.resolve()), 'reason': reason}
        else:
            included[name] = entry
    manifest = {
        'schema': 'dancemotion.step69.return.v1', 'status': status,
        'successful_execution': successful,
        'scope': 'A bounded image-fitting diagnostic and its actual execution evidence; no independent generalization test.',
        'files': included, 'omitted_files': omitted,
        'package_manifest_sha256': sha(root / 'SHA256SUMS.json') if (root / 'SHA256SUMS.json').is_file() else None,
    }
    descriptor, temporary = tempfile.mkstemp(prefix='.step69-return-', suffix='.zip', dir=root)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
            for name in included:
                archive.write(paths[name], name)
            archive.writestr('return_manifest.json', encoded(manifest))
        with ZipFile(temporary) as archive:
            require(archive.testzip() is None, 'Return ZIP CRC check failed')
            require(set(archive.namelist()) == set(included) | {'return_manifest.json'}, 'Return ZIP inventory differs')
            require(strict_json(archive.read('return_manifest.json')) == manifest, 'Return manifest differs')
            for name, expected in included.items():
                require(digest(archive.read(name)) == expected['sha256'], 'Return ZIP payload differs: ' + name)
        for name, expected in {**included, **omitted}.items():
            require(sha(paths[name]) == expected['sha256'], 'Local evidence changed while packaging: ' + name)
        os.link(temporary, target, follow_symlinks=False)
    finally:
        temporary.unlink(missing_ok=True)
    return target
