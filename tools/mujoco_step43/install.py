#!/usr/bin/env python3
"""Guarded shared schedule/scoring/clock extension, never a controller patch."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
sys.dont_write_bytecode = True
from coordinated_study import ordinary, require, digest, strict_json, checkpoint, REPLACEMENTS
HERE = Path(__file__).resolve().parent


def payloads():
    manifest = strict_json((HERE/'schedule_manifest.json').read_bytes())
    require(set(manifest['files']) == REPLACEMENTS, 'Unexpected install scope')
    data = {}
    for rel,item in manifest['files'].items():
        raw = ordinary(HERE,item['payload']).read_bytes()
        require(digest(raw) == item['after_sha256'], 'Payload digest mismatch: '+rel)
        compile(raw,rel,'exec'); data[rel] = raw
    return manifest,data


def check(root):
    manifest,data = payloads(); old = {}; states = []
    for rel,item in manifest['files'].items():
        raw = ordinary(root,rel).read_bytes(); sha = digest(raw); old[rel] = raw
        require(sha in (item['before_sha256'],item['after_sha256']), 'Changed source: '+rel)
        states.append(sha == item['after_sha256'])
    require(all(states) or not any(states), 'Partial source transition; preserve files and reconcile first')
    return old,all(states)


def run_test(command, cwd, limit=1800.):
    start = time.monotonic()
    process = subprocess.Popen(command,cwd=cwd,start_new_session=(os.name=='posix'))
    try:
        while True:
            try:
                status = process.wait(timeout=min(15.,max(.01,limit-(time.monotonic()-start))))
                require(status == 0, 'Preflight test failed: '+Path(command[2]).name)
                return
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic()-start
                require(elapsed < limit, 'Preflight timed out: '+Path(command[2]).name)
                print(f'PREFLIGHT_RUNNING {Path(command[2]).name}: elapsed={elapsed:.0f}s; no verdict yet',flush=True)
    finally:
        if process.poll() is None:
            if os.name == 'posix': os.killpg(process.pid,signal.SIGTERM)
            else: process.terminate()
            try: process.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                if os.name == 'posix': os.killpg(process.pid,signal.SIGKILL)
                else: process.kill()
                process.wait()


def preflight(root):
    manifest,data = payloads()
    with tempfile.TemporaryDirectory(prefix='.step43-preflight-',dir=ordinary(root,'data')) as td:
        stage = Path(td); s38 = stage/'step38'; s42 = stage/'step42'
        for source,destination in ((root/'tools/mujoco_step38',s38),(root/'tools/mujoco_step42',s42)):
            destination.mkdir()
            for p in source.iterdir():
                if p.is_file() and p.suffix in ('.py','.json','.sh'):
                    require(not p.is_symlink(), 'Symlink preflight input')
                    shutil.copyfile(p,destination/p.name)
        for rel,raw in data.items():
            target = s42 if 'mujoco_step42/' in rel else s38
            (target/Path(rel).name).write_bytes(raw)
        tests = [(s38/'test_moving_reference.py',['--project',str(root)]),
                 (s38/'test_recorded_motion.py',['--project',str(root)]),
                 (s42/'test_asymmetric.py',['--project',str(root),'--reference-dir',str(s38)]),
                 (HERE/'test_coordination.py',['--project',str(root),'--reference-dir',str(s38),
                                              '--comparison-dir',str(s42)])]
        # The inherited Step42 receipt test intentionally uses the old installed
        # root while the candidate modules execute in the temporary directories.
        # After this upgrade, that old source-version test is not a new-run gate.
        for script,args in tests:
            print('Preflight:',script.name,flush=True)
            run_test([sys.executable,'-B',str(script),*args],root)
    print('STEP43_PREFLIGHT_PASS (reference/recording tests; not native dynamics)',flush=True)


def publish(path, raw, replace=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp = tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        if replace: os.replace(tmp,path)
        else: os.link(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def apply(root, write=True):
    root = Path(root).resolve(); old,done = check(root)
    *_,snapshots = checkpoint(root,'after' if done else 'before')
    if done:
        # Repeating installation must verify the installed bytes and checkpoint,
        # not replay a historical receipt test against deliberately upgraded code.
        print('STEP43_SCHEDULE_ALREADY_INSTALLED',flush=True)
        return None
    preflight(root)
    for p,raw in snapshots.items():
        require(Path(p).read_bytes() == raw, 'Input changed during preflight: '+p)
    require(check(root) == (old,done), 'Source changed during preflight')
    if not write:
        print('STEP43_CHECK_ONLY_PASS',flush=True); return None
    manifest,data = payloads()
    backup = ordinary(root,'data/source_backups/step43-arm-schedule-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    backup.mkdir(parents=True,exist_ok=False)
    for rel,raw in old.items(): publish(backup/rel,raw)
    publish(backup/'schedule_manifest.json',(HERE/'schedule_manifest.json').read_bytes())
    written = []
    try:
        for rel,raw in data.items():
            path = ordinary(root,rel)
            require(path.read_bytes() == old[rel], 'Source changed before replacement: '+rel)
            publish(path,raw,replace=True); written.append(rel)
            print('Installed:',rel,flush=True)
        require(check(root)[1], 'Installed payload mismatch')
    except BaseException:
        for rel in reversed(written):
            path = ordinary(root,rel)
            if path.is_file() and path.read_bytes() == data[rel]:
                publish(path,old[rel],replace=True)
            else:
                print('Preserved later edit during rollback:',rel,file=sys.stderr,flush=True)
        raise
    print('Checkpoint:',backup,flush=True)
    print('STEP43_ARM_SCHEDULE_INSTALLED',flush=True)
    return backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default='.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--apply',action='store_true'); group.add_argument('--check',action='store_true')
    args = parser.parse_args()
    try: apply(args.project,args.apply)
    except Exception as error:
        raise SystemExit('STEP43_INSTALL_STOP: '+str(error)) from None

if __name__ == '__main__': main()
