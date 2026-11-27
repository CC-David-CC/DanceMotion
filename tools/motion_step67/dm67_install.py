"""Guarded four-file canonical-receipt/provenance migration with exact backups."""
from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from dm67_common import (HERE, PACKAGE, RECEIPT, checkpoint, expected_files)
from dm67_io import *

REPLACED = frozenset((
    'src/recorded_motion.py',
    'tools/capture_step40/dependencies.json',
    'tools/crowd_step65/dm65_catalog.py',
    'tools/crowd_step65/SHA256SUMS.json',
))


def specification():
    migration = read(HERE, 'migration.json')
    require(set(migration['files']) == REPLACED, 'Unexpected recording-source migration scope')
    for relative, item in migration['files'].items():
        require(sha(safe(HERE, item['payload'])) == item['after'], 'Migration payload differs: ' + relative)
        require(sha(safe(HERE, item['fixture'])) == item['before'], 'Original migration fixture differs')
        if relative.endswith('.py'):
            compile(safe(HERE, item['payload']).read_bytes(), relative, 'exec')
    return migration


def current(root):
    migration = specification()
    states = []
    for relative, item in migration['files'].items():
        actual = sha(safe(root, relative))
        require(actual in (item['before'], item['after']), 'Source changed; preserve the local edit: ' + relative)
        states.append(actual == item['after'])
    require(all(states) or not any(states), 'Partial source migration; preserve files for review')
    installed = all(states)
    path = safe(root, RECEIPT, exists=False)
    if installed:
        receipt = read(root, RECEIPT)
        require(receipt['schema'] == 'dancemotion.step67.recording_installation.v1'
                and receipt['migration'] == migration, 'Source installation receipt differs')
        for relative, item in migration['files'].items():
            require(sha(safe(root, receipt['backup_directory'] + '/' + relative)) == item['before'],
                    'Original source backup differs')
    else:
        require(not path.exists(), 'Installation receipt exists without its source migration')
    return installed


def atomic_bytes(path, raw, replace=False):
    require(not path.is_symlink(), 'Symlink publication refused')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def preflight(root, installed):
    """Test the actual payload through existing import/geometry code in isolation."""
    files = expected_files(installed)
    recheck(root, files)
    with tempfile.TemporaryDirectory(prefix='dancemotion-step67-preflight-') as temporary:
        staged = Path(temporary)
        for relative in files:
            destination = staged / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe(root, relative), destination)
        for path in HERE.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                destination = staged / PACKAGE / path.relative_to(HERE)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        for relative, entry in specification()['files'].items():
            destination = staged / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe(HERE, entry['payload']), destination)
        output = staged / 'preflight_result.json'
        command = [sys.executable, '-B', str(staged / PACKAGE / 'dm67_preflight.py'),
                   '--project', str(staged), '--output', str(output)]
        print('STEP67_ISOLATED_IMPORT_AND_GEOMETRY_PREFLIGHT', flush=True)
        process = subprocess.Popen(command, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    print('STEP67_PREFLIGHT_RUNNING native_steps=0 renders=0', flush=True)
            require(process.returncode == 0, 'Staged canonical import/provenance/geometry preflight failed')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        result = strict_json(output.read_bytes())
        require(result['status'] == 'STEP67_SOURCE_PREFLIGHT_VERIFIED'
                and result['simulation_steps'] == result['renders'] == 0,
                'Unexpected preflight receipt')
    recheck(root, files)
    return result


def install(root, prepared):
    migration = specification()
    if current(root):
        print('STEP67_RECORDING_SOURCES_ALREADY_INSTALLED', flush=True)
        return read(root, RECEIPT)
    require(prepared['status'] == 'STEP67_SOURCE_PREFLIGHT_VERIFIED', 'Successful staged source checks required')
    recheck(root, expected_files(False))
    old = {relative: safe(root, relative).read_bytes() for relative in REPLACED}
    payload = {relative: safe(HERE, row['payload']).read_bytes() for relative, row in migration['files'].items()}
    backup_relative = 'data/source_backups/step67-recording-lineage-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = safe(root, backup_relative, exists=False)
    backup.mkdir(parents=True, exist_ok=False)
    for relative, raw in old.items():
        atomic_bytes(safe(root, backup_relative + '/' + relative, exists=False), raw)
    publish(backup / 'migration.json', migration)
    receipt = {
        'schema': 'dancemotion.step67.recording_installation.v1',
        'migration': migration, 'backup_directory': backup_relative,
        'preflight': prepared,
        'historical_reports_rewritten': False,
        'semantics': 'Guarded per-file publication with best-effort rollback; not an atomic multi-file transaction or filesystem lock.',
    }
    committed, receipt_written = [], False
    try:
        for relative, raw in payload.items():
            path = safe(root, relative)
            require(path.read_bytes() == old[relative], 'Concurrent source edit: ' + relative)
            atomic_bytes(path, raw, replace=True)
            committed.append(relative)
        recheck(root, expected_files(True))
        atomic_bytes(safe(root, RECEIPT, exists=False), encoded(receipt))
        receipt_written = True
        require(current(root), 'Source migration failed its own receipt check')
    except BaseException:
        if receipt_written:
            try:
                path = safe(root, RECEIPT, exists=False)
                if path.is_file() and path.read_bytes() == encoded(receipt):
                    path.unlink()
            except (OSError, ValueError) as recovery_error:
                print('STEP67_ROLLBACK_PRESERVED_RECEIPT ' + str(recovery_error), file=sys.stderr, flush=True)
        for relative in reversed(committed):
            try:
                path = safe(root, relative, exists=False)
                if path.is_file() and path.read_bytes() == payload[relative]:
                    atomic_bytes(path, old[relative], replace=True)
                else:
                    print('STEP67_ROLLBACK_PRESERVED_CONCURRENT_EDIT ' + relative, file=sys.stderr, flush=True)
            except (OSError, ValueError) as recovery_error:
                print('STEP67_ROLLBACK_PATH_UNAVAILABLE ' + relative + ': ' + str(recovery_error),
                      file=sys.stderr, flush=True)
        raise
    print('STEP67_RECORDING_SOURCES_INSTALLED backup=' + str(backup), flush=True)
    return receipt
