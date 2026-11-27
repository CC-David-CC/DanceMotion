"""One guarded extraction migration with original bytes and a current manifest."""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import tempfile

from dm66_common import (HERE, INSTALL_RECEIPT, require, digest, read, encoded,
                         safe, publish, verify_files, source_hashes)

REPLACED = frozenset(('tools/mujoco_step50/whole_study.py',
                      'tools/mujoco_step50/checkpoint.json',
                      'tools/mujoco_step50/SHA256SUMS.json'))
ADDED = 'src/support_aware_episode.py'


def payloads():
    migration = read(HERE, 'migration.json')
    require(set(migration['files']) == REPLACED | {ADDED}, 'Unexpected source migration scope')
    data = {}
    for relative, item in migration['files'].items():
        require((item['before'] is None) == (relative == ADDED), 'Incorrect source creation contract')
        raw = safe(HERE, item['payload']).read_bytes()
        require(digest(raw) == item['after'], 'Migration payload changed: ' + relative)
        if relative.endswith('.py'):
            compile(raw, relative, 'exec')
        data[relative] = raw
    return migration, data


def current(root):
    migration, data = payloads()
    old, after = {}, []
    for relative, item in migration['files'].items():
        path = safe(root, relative)
        raw = path.read_bytes() if path.is_file() else None
        require(not path.exists() or path.is_file(), 'Source path is not a regular file')
        actual = digest(raw) if raw is not None else None
        require(actual in (item['before'], item['after']),
                'Source differs; preserve the local edit: ' + relative)
        old[relative] = raw
        after.append(actual == item['after'])
    require(all(after) or not any(after), 'Partial source migration; preserve files for review')
    done = all(after)
    receipt = safe(root, INSTALL_RECEIPT)
    if done:
        require(receipt.is_file(), 'Installed shared executor has no installation receipt')
        record = read(root, INSTALL_RECEIPT)
        require(record['schema'] == 'dancemotion.step66.shared_episode_installation.v1'
                and record['migration'] == migration, 'Installation receipt differs')
        for relative in REPLACED:
            backup = safe(root, record['backup_directory'] + '/' + relative)
            require(digest(backup.read_bytes()) == migration['files'][relative]['before'],
                    'Original source backup differs')
    else:
        require(not receipt.exists(), 'Receipt exists without its declared source migration')
    return old, done


def atomic_publish(path, raw, replace=False):
    require(not path.is_symlink(), 'Symlink publication refused')
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def install(root):
    migration, data = payloads()
    old, done = current(root)
    verify_files(root, source_hashes(done))
    if done:
        print('STEP66_SHARED_EPISODE_ALREADY_INSTALLED', flush=True)
        return read(root, INSTALL_RECEIPT)
    backup_relative = 'data/source_backups/step66-shared-episode-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = safe(root, backup_relative)
    backup.mkdir(parents=True, exist_ok=False)
    for relative in sorted(REPLACED):
        atomic_publish(safe(root, backup_relative + '/' + relative), old[relative])
    publish(backup / 'migration.json', migration)
    receipt = {
        'schema': 'dancemotion.step66.shared_episode_installation.v1',
        'migration': migration,
        'backup_directory': backup_relative,
        'historical_reports_rewritten': False,
        'semantics': 'Guarded per-file publication with best-effort rollback; not a filesystem lock or atomic multi-file transaction.',
    }
    committed = []
    receipt_written = False
    try:
        for relative, raw in data.items():
            path = safe(root, relative)
            actual = path.read_bytes() if path.is_file() else None
            require(actual == old[relative], 'Concurrent source edit before publication: ' + relative)
            atomic_publish(path, raw, replace=relative in REPLACED)
            committed.append(relative)
        verify_files(root, source_hashes(True))
        atomic_publish(safe(root, INSTALL_RECEIPT), encoded(receipt))
        receipt_written = True
        require(current(root)[1], 'Installation did not close its own contract')
    except BaseException:
        if receipt_written:
            path = safe(root, INSTALL_RECEIPT)
            if path.read_bytes() == encoded(receipt):
                path.unlink()
        for relative in reversed(committed):
            path = safe(root, relative)
            if path.is_file() and path.read_bytes() == data[relative]:
                if old[relative] is None:
                    path.unlink()
                else:
                    atomic_publish(path, old[relative], replace=True)
            else:
                print('STEP66_ROLLBACK_PRESERVED_CONCURRENT_EDIT ' + relative, file=sys.stderr)
        raise
    print('STEP66_SHARED_EPISODE_INSTALLED backup=' + str(backup), flush=True)
    return receipt
