#!/usr/bin/env python3
"""Recognize a second complete recording receipt through the SAME importer.

Only the importer and the capture dependency digest change. Exact backups,
create-only receipt, cold preflight, guarded best-effort rollback. Not an atomic
multi-file transaction; run one writer and do not edit sources concurrently.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from common import HERE, CHANGED, RECEIPT, require, strict_json, safe_path, sha, publish, encoded, package_manifest, checkpoint_inputs


def specification():
    m = strict_json((HERE/'migration.json').read_bytes())
    require(set(m['files']) == set(CHANGED), 'Source migration scope changed')
    for rel, item in m['files'].items():
        require(sha(safe_path(HERE, item['fixture'], file=True)) == item['before'], 'Before fixture changed: ' + rel)
        require(sha(safe_path(HERE, item['payload'], file=True)) == item['after'], 'Payload changed: ' + rel)
    return m


def check(root):
    m = specification()
    runtime = strict_json((HERE/'runtime.json').read_bytes())
    for rel, h in runtime.items():
        require(sha(safe_path(root, rel, file=True)) == h, 'Unrecognized runtime edit: ' + rel)
    states = []
    for rel, item in m['files'].items():
        h = sha(safe_path(root, rel, file=True))
        require(h in (item['before'], item['after']), 'Unrecognized source edit; preserve it: ' + rel)
        states.append('before' if h == item['before'] else 'after')
    require(len(set(states)) == 1, 'Mixed source migration; preserve files and diagnose')
    receipt = safe_path(root, RECEIPT)
    if states[0] == 'before':
        require(not receipt.exists(), 'Installation receipt occupied before migration')
        return 'before', m
    require(receipt.is_file(), 'Updated sources lack their installation receipt')
    r = strict_json(receipt.read_bytes())
    require(r.get('migration') == m and r.get('status') == 'STEP51_RECORDED_INPUT_INSTALLED',
            'Installation receipt conflict')
    for rel, item in m['files'].items():
        require(sha(safe_path(root, r['backup_directory']+'/'+rel, file=True)) == item['before'], 'Backup changed: ' + rel)
    return 'after', m


def run_test(cmd, name):
    print('STEP51_PREFLIGHT '+name, flush=True)
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE':'1'}
    with subprocess.Popen(cmd, env=env) as proc:
        started = time.monotonic()
        while True:
            try: rc = proc.wait(timeout=15); break
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic()-started
                print(f'STEP51_PREFLIGHT_RUNNING {name} elapsed={elapsed:.0f}s; no verdict yet', flush=True)
                if elapsed > 1800:
                    proc.terminate()
                    try: proc.wait(timeout=5)
                    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                    raise RuntimeError('Preflight budget exceeded: '+name)
        require(rc == 0, 'Preflight failed: '+name+'; existing project sources not replaced')


def preflight(root):
    cp, _ = checkpoint_inputs(root)
    with tempfile.TemporaryDirectory(prefix='dancemotion-step51-preflight-') as tmp:
        staged = Path(tmp)
        runtime = strict_json((HERE/'runtime.json').read_bytes())
        files = set(runtime) | set(CHANGED)
        files.update([cp[k] for k in ('report','canonical_file','model_file','stage_source','previous_inspection_report')])
        # The unchanged capture suites exercise the previous accepted recording.
        old = strict_json(safe_path(root,'data/physics_step39.json',file=True).read_bytes())['motion']
        files.update(['data/physics_step39.json', 'data/physics_step39_inspection_report.json',
                      old['source_report'],old['canonical_file'],old['physics_model_file'],old['stage_source']])
        for rel in sorted(files):
            dest = staged/rel; dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(safe_path(root,rel,file=True),dest)
        for rel,item in specification()['files'].items():
            shutil.copyfile(HERE/item['payload'],staged/rel)
        tests = [([sys.executable,'-B',str(HERE/'test_pipeline.py'),'--project',str(staged)], 'whole-body import and capture contracts'),
                 ([sys.executable,'-B',str(HERE/'test_return.py'),'--project',str(staged)], 'return artifact contracts'),
                 ([sys.executable,'-B',str(staged/'tests/test_recorded_motion.py')], 'unchanged recording importer'),
                 ([sys.executable,'-B',str(staged/'tests/test_scene_contract.py')], 'unchanged scene contract'),
                 ([sys.executable,'-B',str(staged/'tests/test_inspection_scene.py')], 'unchanged inspection exporter'),
                 ([sys.executable,'-B',str(staged/'tests/test_inspection_viewports.py')], 'unchanged viewport checks'),
                 ([sys.executable,'-B',str(staged/'tools/capture_step40/test_capture.py'),'--project',str(staged)], 'unchanged capture tests'),
                 ([sys.executable,'-B',str(staged/'tools/capture_step41/test_sequence.py'),'--project',str(staged)], 'unchanged sequence tests')]
        for cmd, name in tests: run_test(cmd,name)
    print('STEP51_PREFLIGHT_PASS (no Blender or physics execution)',flush=True)


def replace_bytes(dest, raw, operation=os.replace):
    fd, name = tempfile.mkstemp(prefix='.step51-',dir=dest.parent)
    try:
        with os.fdopen(fd,'wb') as f: f.write(raw)
        operation(name,dest)
    finally:
        if Path(name).exists(): Path(name).unlink()


def commit(root, *, operation=os.replace):
    state,m = check(root); require(state == 'before', 'Project changed before publication')
    checkpoint_inputs(root)
    relative = 'data/source_backups/step51-recording-input-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup = safe_path(root,relative); backup.mkdir(parents=True,exist_ok=False)
    for rel,item in m['files'].items():
        src=safe_path(root,rel,file=True); require(sha(src)==item['before'],'Concurrent source edit before backup')
        dest=backup/rel;dest.parent.mkdir(parents=True,exist_ok=True);publish(dest,src.read_bytes())
    journal={'status':'INSTALLING','migration':m,'backup_directory':relative}
    publish(backup/'journal.json',journal)
    written=[]
    try:
        for rel,item in m['files'].items():
            dest=safe_path(root,rel,file=True)
            require(sha(dest)==item['before'],'Concurrent source edit: '+rel)
            replace_bytes(dest,(HERE/item['payload']).read_bytes(),operation)
            written.append(rel)
            require(sha(dest)==item['after'],'Installed bytes differ: '+rel)
        receipt={'status':'STEP51_RECORDED_INPUT_INSTALLED','migration':m,'backup_directory':relative,
                 'semantics':'Per-file guarded replacement and best-effort rollback; no multi-file atomicity or writer lock.'}
        publish(safe_path(root,RECEIPT),receipt)
    except BaseException:
        conflicts=[]
        for rel in reversed(written):
            dest=safe_path(root,rel)
            if not dest.is_file() or sha(dest)!=m['files'][rel]['after']:
                conflicts.append(rel);continue
            replace_bytes(dest,(backup/rel).read_bytes())
        journal.update(status='INSTALLATION_FAILED',concurrent_edits_preserved=conflicts)
        (backup/'journal.json').write_bytes(encoded(journal))
        raise
    journal['status']='STEP51_RECORDED_INPUT_INSTALLED'
    (backup/'journal.json').write_bytes(encoded(journal))
    return relative


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.');p.add_argument('--apply',action='store_true')
    a=p.parse_args();root=Path(a.project).expanduser().resolve()
    package_manifest();state,_=check(root);checkpoint_inputs(root)
    if state=='after':
        print('STEP51_RECORDED_INPUT_ALREADY_INSTALLED (sources, receipt, exact backups verified)',flush=True);return
    preflight(root)
    if not a.apply: return
    backup=commit(root)
    print('STEP51_RECORDED_INPUT_INSTALLED',flush=True);print('Backup: '+str(root/backup),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        print('STEP51_INSTALL_STOP: '+str(error),flush=True);raise
