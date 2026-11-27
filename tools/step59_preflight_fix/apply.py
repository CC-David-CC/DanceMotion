#!/usr/bin/env python3
"""Guarded repair of Step59 test-fixture isolation and preflight diagnostics.

No render, native geometry, physics, dependency install, or old-output deletion.
The five changed files are confined to tools/occlusion_step59. A staged copy runs
all contract tests before publication. This is per-file replacement with guarded
rollback, not a filesystem transaction or a concurrent-writer lock.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import traceback
import uuid

HERE = Path(__file__).resolve().parent
TARGET = 'tools/occlusion_step59'
RECEIPT = 'data/step59_preflight_repair.json'
CHANGED = ('README.md', 'test_step59.py', 'test_workflow.py', 'workflow.py', 'SHA256SUMS.json')
OUTPUTS = ('data/occlusion_step59', 'renders/occlusion_step59', 'data/occlusion_step59_return.zip')


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_json(path: Path) -> dict:
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, 'Duplicate JSON key: ' + key)
            out[key] = value
        return out
    return json.loads(path.read_text(), object_pairs_hook=pairs)


def safe(root: Path, relative: str) -> Path:
    require(isinstance(relative, str) and bool(relative), 'Missing relative path')
    require('\\' not in relative and '\0' not in relative, 'Invalid path')
    require(not Path(relative).is_absolute(), 'Absolute path refused')
    require(all(p not in ('', '.', '..') for p in relative.split('/')), 'Path escape refused')
    out = root
    for part in relative.split('/'):
        out /= part
        require(not out.is_symlink(), 'Symlink refused: ' + str(out))
    return out


def inventory(directory: Path) -> dict[str, str]:
    out = {}
    for path in directory.rglob('*'):
        if '__pycache__' in path.relative_to(directory).parts:
            continue
        require(not path.is_symlink(), 'Package symlink refused: ' + str(path))
        if path.is_file():
            out[path.relative_to(directory).as_posix()] = digest(path.read_bytes())
    return out


def publish(path: Path, raw: bytes) -> None:
    require(not path.is_symlink(), 'Symlink publication refused')
    with path.open('xb') as stream:
        stream.write(raw)


def encoded(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def load_revision() -> tuple[dict, dict[str, bytes]]:
    migration = read_json(HERE / 'migration.json')
    require(tuple(migration['changed']) == CHANGED, 'Unexpected repair scope')
    before, after = migration['before'], migration['after']
    require(set(before) == set(after), 'Repair must not change package inventory')
    require({k for k in before if before[k] != after[k]} == set(CHANGED), 'Unexpected changed files')
    payload = {}
    require({p.name for p in (HERE / 'payload').iterdir()} == set(CHANGED), 'Unexpected payload inventory')
    for name in CHANGED:
        path = safe(HERE, 'payload/' + name)
        raw = path.read_bytes()
        require(digest(raw) == after[name], 'Repair payload hash mismatch: ' + name)
        if name.endswith('.py'):
            compile(raw, name, 'exec')
        payload[name] = raw
    payload_manifest = json.loads(payload['SHA256SUMS.json'])
    require(payload_manifest == {k: v for k, v in after.items() if k != 'SHA256SUMS.json'}, 'Revised manifest mismatch')
    return migration, payload


def stage_tests(root: Path, payload: dict[str, bytes]) -> None:
    # Ordinary copies work regardless of the mount that owns TemporaryDirectory.
    with tempfile.TemporaryDirectory(prefix='step59-repair-stage-') as temp:
        stage = Path(temp) / 'package'
        shutil.copytree(safe(root, TARGET), stage, ignore=shutil.ignore_patterns('__pycache__'))
        for name, raw in payload.items():
            (stage / name).write_bytes(raw)
        for test in ('test_step59.py', 'test_workflow.py'):
            print('STEP59_REPAIR_PREFLIGHT ' + test, flush=True)
            subprocess.run([sys.executable, '-B', str(stage / test), '--project', str(root)],
                           cwd=root, check=True)


def replace_guarded(path: Path, expected: str, raw: bytes) -> None:
    require(not path.is_symlink() and path.is_file(), 'Unsafe replacement: ' + str(path))
    require(digest(path.read_bytes()) == expected, 'File changed before replacement: ' + str(path))
    # Stage beside the destination; os.replace must not cross filesystems.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix='.' + path.name + '.', suffix='.step59-repair',
                                         dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))
        require(not path.is_symlink() and digest(path.read_bytes()) == expected,
                'Concurrent source edit: ' + str(path))
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def installed_receipt(root: Path, migration: dict) -> dict:
    receipt = read_json(safe(root, RECEIPT))
    require(receipt.get('status') == 'STEP59_PREFLIGHT_REPAIR_INSTALLED', 'Invalid repair receipt')
    require(receipt.get('migration') == migration, 'Different repair receipt')
    backup = receipt['backup_directory']
    for name in CHANGED:
        require(digest(safe(root, backup + '/' + name).read_bytes()) == migration['before'][name],
                'Original backup changed: ' + name)
    return receipt


def apply(root: Path, commit: bool = True) -> dict:
    migration, payload = load_revision()
    for folder in ('src', 'data', 'tools'):
        require(safe(root, folder).is_dir(), 'Run from the existing DanceMotion project: missing ' + folder)
    target = safe(root, TARGET)
    require(target.is_dir(), 'Original Step59 tool is missing')
    current = inventory(target)
    if current == migration['after']:
        receipt = installed_receipt(root, migration)
        print('STEP59_PREFLIGHT_REPAIR_ALREADY_INSTALLED (verified files and original backups)', flush=True)
        return receipt
    require(current == migration['before'],
            'Step59 package differs from the supplied original; preserving it without edits')
    for output in OUTPUTS:
        require(not safe(root, output).exists(), 'Output occupied; preserve it: ' + output)
    require(not safe(root, RECEIPT).exists(), 'Repair receipt already occupied')
    stage_tests(root, payload)
    require(inventory(target) == migration['before'], 'Original tool changed during repair preflight')
    if not commit:
        print('STEP59_PREFLIGHT_REPAIR_CHECKED (no project changes)', flush=True)
        return {'status': 'STEP59_PREFLIGHT_REPAIR_CHECKED'}
    for output in OUTPUTS:
        require(not safe(root, output).exists(), 'Output appeared during repair; preserve it: ' + output)
    backup_rel = ('data/source_backups/step59-preflight-' +
                  datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid.uuid4().hex[:8])
    backup = safe(root, backup_rel)
    backup.mkdir(parents=True, exist_ok=False)
    for name in CHANGED:
        raw = safe(root, TARGET + '/' + name).read_bytes()
        require(digest(raw) == migration['before'][name], 'Original source changed before backup: ' + name)
        publish(backup / name, raw)
    publish(backup / 'migration.json', encoded(migration))
    modified = []
    try:
        for name in CHANGED:
            replace_guarded(safe(root, TARGET + '/' + name), migration['before'][name], payload[name])
            modified.append(name)
        require(inventory(target) == migration['after'], 'Installed package hash mismatch')
        receipt = {'status': 'STEP59_PREFLIGHT_REPAIR_INSTALLED', 'migration': migration,
                   'backup_directory': backup_rel,
                   'scope': 'Test fixture copies, cleanup, diagnostics, tests, documentation and package manifest only',
                   'native_measurement_started': False,
                   'semantics': 'Per-file guarded replacement; best-effort rollback; no concurrent-writer lock'}
        publish(safe(root, RECEIPT), encoded(receipt))
    except BaseException:
        for name in reversed(modified):
            path = safe(root, TARGET + '/' + name)
            try:
                if path.is_file() and digest(path.read_bytes()) == migration['after'][name]:
                    replace_guarded(path, migration['after'][name], (backup / name).read_bytes())
                else:
                    print('STEP59_REPAIR_PRESERVED_CONCURRENT_EDIT ' + str(path), file=sys.stderr)
            except Exception as rollback_error:
                print('STEP59_REPAIR_ROLLBACK_STOP ' + str(rollback_error), file=sys.stderr)
        raise
    print('STEP59_PREFLIGHT_REPAIR_INSTALLED', flush=True)
    print('Backup: ' + str(backup), flush=True)
    print('Continue: bash tools/occlusion_step59/run.sh', flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='.')
    parser.add_argument('--apply', action='store_true', help='Install after staged preflight; default only checks')
    args = parser.parse_args()
    try:
        apply(Path(args.project).expanduser().resolve(), commit=args.apply)
    except Exception as error:
        print('STEP59_PREFLIGHT_REPAIR_STOP: ' + str(error), file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)
