"""Standard-library remote setup, kept as ordinary Python source.

The laptop sends this source unchanged to python3 with operation arguments in
separate argv entries. No second Python string-literal parser constructs it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

MARKER = 'STEP72_LAPTOP_JSON '


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def ordinary(value):
    path = Path(value)
    require(path.is_absolute(), 'Remote path must be absolute: ' + str(path))
    for parent in (path, *path.parents):
        require(not parent.is_symlink(), 'Symlink remote path refused: ' + str(parent))
    return path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def home():
    return {'home': str(Path.home()), 'hostname': platform.node(),
            'system': platform.system(), 'python': sys.version}


def ensure_stage(value, owner_json):
    path = ordinary(value)
    expected = json.loads(owner_json)
    require(isinstance(expected, dict) and expected.get('session_id') == path.name
            and expected.get('stage') == str(path), 'Remote session identity differs')
    owner = ordinary(path / 'laptop_session.json')
    if path.exists():
        require(path.is_dir() and owner.is_file()
                and json.loads(owner.read_text(encoding='utf-8')) == expected,
                'Existing remote directory belongs to another session: ' + str(path))
    else:
        path.mkdir(parents=True, exist_ok=False)
        with owner.open('x', encoding='utf-8') as stream:
            json.dump(expected, stream, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(path)
        sync_directory(path.parent)
    return {'stage': str(path), 'session_id': expected['session_id']}


def check_upload(value, expected):
    path = ordinary(value)
    exists = path.exists()
    if exists:
        require(path.is_file() and sha(path) == expected,
                'Existing transferred file has different bytes: ' + str(path))
    return {'already_verified': exists}


def publish_upload(temporary, destination, expected):
    source, target = ordinary(temporary), ordinary(destination)
    require(source.is_file() and sha(source) == expected, 'Uploaded bytes differ: ' + str(source))
    with source.open('rb') as stream:
        os.fsync(stream.fileno())
    os.link(source, target, follow_symlinks=False)
    source.unlink()
    sync_directory(target.parent)
    return {'published': str(target), 'sha256': expected}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('home')
    stage = actions.add_parser('ensure-stage')
    stage.add_argument('path')
    stage.add_argument('owner_json')
    check = actions.add_parser('check-upload')
    check.add_argument('path')
    check.add_argument('sha256')
    upload = actions.add_parser('publish-upload')
    upload.add_argument('temporary')
    upload.add_argument('destination')
    upload.add_argument('sha256')
    args = parser.parse_args(argv)
    try:
        if args.action == 'home':
            result = home()
        elif args.action == 'ensure-stage':
            result = ensure_stage(args.path, args.owner_json)
        elif args.action == 'check-upload':
            result = check_upload(args.path, args.sha256)
        else:
            result = publish_upload(args.temporary, args.destination, args.sha256)
        print(MARKER + json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        print(MARKER + json.dumps({'state': 'error', 'ok': False,
                                  'error_type': type(error).__name__, 'error': str(error)}), flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == '__main__':
    raise SystemExit(main())
