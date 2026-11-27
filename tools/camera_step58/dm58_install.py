"""Two-file, hash-guarded capture-work migration with exact backups."""
from __future__ import annotations
import os, shutil, subprocess, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path
from dm58_common import *


def state(root):
    spec = read(HERE, 'migration.json'); states = []
    for rel, item in spec['files'].items():
        actual = sha(safe(root, rel))
        require(actual in (item['before'], item['after']), 'Unrecognized edit; preserved: ' + rel)
        states.append('after' if actual == item['after'] else 'before')
    require(len(set(states)) == 1, 'Mixed migration; preserve files and inspect backups')
    receipt = safe(root, RECEIPT, False)
    if states[0] == 'after':
        require(receipt.exists(), 'Installed files require a migration receipt')
        saved = read(root, RECEIPT)
        require(saved['migration'] == spec, 'Migration receipt conflict')
        for rel, item in spec['files'].items():
            require(sha(safe(root, saved['backup_directory']+'/'+rel)) == item['before'], 'Backup changed: ' + rel)
    else:
        require(not receipt.exists(), 'Migration receipt already occupied')
    return states[0]


def replace(path, raw):
    fd, temp = tempfile.mkstemp(prefix='.step58-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f: f.write(raw)
        os.replace(temp, path)
    finally:
        if Path(temp).exists(): Path(temp).unlink()


def commit(root):
    require(state(root) == 'before', 'Source changed before commit')
    spec = read(HERE, 'migration.json')
    backup = 'data/source_backups/step58-capture-work-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    safe(root, backup, False).mkdir(parents=True, exist_ok=False)
    for rel, item in spec['files'].items():
        dest = safe(root, backup+'/'+rel, False); dest.parent.mkdir(parents=True, exist_ok=True)
        publish(dest, safe(root, rel).read_bytes())
        require(sha(dest) == item['before'], 'Concurrent source change')
    publish(safe(root, backup+'/migration.json', False), spec)
    written = []
    try:
        for rel, item in spec['files'].items():
            path = safe(root, rel); require(sha(path) == item['before'], 'Concurrent source edit: ' + rel)
            raw = safe(HERE, item['payload']).read_bytes()
            require(digest(raw) == item['after'], 'Payload changed')
            replace(path, raw); written.append(rel)
        publish(safe(root, RECEIPT, False), {'status':'STEP58_CAPTURE_WORK_INSTALLED', 'migration':spec,
                'backup_directory':backup, 'semantics':'Guarded per-file replacements; best-effort rollback, no multi-file atomicity or concurrent-writer lock.'})
    except BaseException:
        for rel in reversed(written):
            path = safe(root, rel); item = spec['files'][rel]
            if sha(path) == item['after']: replace(path, safe(root, backup+'/'+rel).read_bytes())
        raise
    require(state(root) == 'after', 'Post-install verification failed')
    return backup


def staged(root, dest):
    spec = read(HERE, 'migration.json')
    for rel in set(read(HERE, 'checkpoint.json')['files']) | set(spec['files']):
        path = dest/rel; path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safe(root, rel), path)
    for rel, item in spec['files'].items():
        (dest/rel).write_bytes(safe(HERE, item['payload']).read_bytes())


def install(root):
    package_check(); checkpoint(root)
    if state(root) == 'after':
        print('STEP58_ALREADY_INSTALLED (receipt and backups verified)', flush=True); return
    with tempfile.TemporaryDirectory(prefix='dancemotion-step58-preflight-') as temp:
        stage = Path(temp); staged(root, stage)
        subprocess.run([sys.executable, '-B', str(HERE/'test_step58.py'), '--project', str(stage)], cwd=stage, check=True)
        subprocess.run([sys.executable, '-B', str(HERE/'test_installation.py')], cwd=stage, check=True)
        for rel in ('tools/capture_step40/test_capture.py', 'tools/capture_step41/test_sequence.py'):
            subprocess.run([sys.executable, '-B', str(stage/rel), '--project', str(stage)], cwd=stage, check=True)
    print('STEP58_PREFLIGHT_PASS (constructed missing-frame images; no native render)', flush=True)
    checkpoint(root); backup = commit(root)
    print('STEP58_CAPTURE_WORK_INSTALLED\nBackup: '+str(root/backup), flush=True)
