#!/usr/bin/env python3
"""Guarded two-file migration to the shared timed-target runner and replay.

No mechanics/controller/test changes. Per-file atomic publication, not an atomic
multi-file transaction. Best-effort rollback never overwrites a later user edit.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
from moving_target_study import ordinary, strict_json, require, digest


def payloads():
    manifest=strict_json((HERE/'runner_manifest.json').read_bytes())
    expected={'tools/mujoco_step36/experiment.py','tools/mujoco_step36/replay.py'}
    require(set(manifest['files'])==expected,'Unexpected install scope')
    result={}
    for rel,item in manifest['files'].items():
        path=ordinary(HERE,item['payload']);raw=path.read_bytes()
        require(digest(raw)==item['after_sha256'],'Payload digest differs: '+rel)
        compile(raw,rel,'exec'); result[rel]=raw
    return manifest,result


def check(root):
    manifest,payload=payloads();old={};states=[]
    for rel,item in manifest['files'].items():
        path=ordinary(root,rel);require(path.is_file(),'Missing runner: '+rel)
        raw=path.read_bytes();sha=digest(raw);old[rel]=raw
        require(sha in (item['before_sha256'],item['after_sha256']),'Changed source: '+rel)
        states.append(sha==item['after_sha256'])
    require(all(states) or not any(states),'Partial runner migration; stop for reconciliation')
    return old,all(states)


def preflight(root):
    manifest,payload=payloads()
    with tempfile.TemporaryDirectory(prefix='.step38-preflight-',dir=ordinary(root,'data')) as td:
        stage=Path(td)
        for p in ordinary(root,'tools/mujoco_step36').iterdir():
            if p.is_file() and p.suffix in ('.py','.sh','.md'):
                require(not p.is_symlink(),'Symlink runner input');shutil.copyfile(p,stage/p.name)
        for rel,raw in payload.items():(stage/Path(rel).name).write_bytes(raw)
        commands=[(stage/'test_posture.py',['--project',str(root)]),
                  (stage/'test_actuation_modes.py',[]),
                  (HERE/'test_moving_reference.py',['--project',str(root),'--runner-dir',str(stage)]),
                  (HERE/'test_recorded_motion.py',['--project',str(root),'--runner-dir',str(stage)])]
        for script,args in commands:
            print('Preflight:',script.name,flush=True)
            subprocess.run([sys.executable,'-B',str(script),*args],cwd=root,check=True,timeout=1800)
    print('STEP38_PREFLIGHT_PASS (contract/array tests, not native physics)',flush=True)


def publish(path,raw,replace=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        if replace:os.replace(tmp,path)
        else:os.link(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)


def apply(root,write=True):
    root=Path(root).resolve();old,done=check(root)
    preflight(root)
    require(check(root)==(old,done),'Source changed during preflight')
    if not write:
        print('STEP38_CHECK_ONLY_PASS',flush=True);return None
    if done:
        print('STEP38_RUNNER_ALREADY_INSTALLED',flush=True);return None
    manifest,payload=payloads()
    checkpoint=ordinary(root,'data/source_backups/step38-timed-reference-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    checkpoint.mkdir(parents=True,exist_ok=False)
    for rel,raw in old.items():publish(checkpoint/rel,raw)
    publish(checkpoint/'manifest.json',(json.dumps(manifest,indent=2)+'\n').encode())
    written=[]
    try:
        for rel,raw in payload.items():
            path=ordinary(root,rel);require(path.read_bytes()==old[rel],'Source changed before replacement')
            publish(path,raw,replace=True);written.append(rel);print('Installed:',rel,flush=True)
        require(check(root)[1],'Installed bytes differ from payload')
    except BaseException:
        for rel in reversed(written):
            path=ordinary(root,rel)
            if path.is_file() and path.read_bytes()==payload[rel]:publish(path,old[rel],replace=True)
            else:print('Preserved later edit during rollback:',rel,file=sys.stderr)
        raise
    print('Checkpoint:',checkpoint,flush=True)
    print('STEP38_TIMED_REFERENCE_RUNNER_INSTALLED',flush=True)
    return checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--apply',action='store_true');g.add_argument('--check',action='store_true')
    a=p.parse_args()
    try:apply(a.project,a.apply)
    except Exception as e:raise SystemExit('STEP38_INSTALL_STOP: '+str(e)) from None

if __name__=='__main__':main()
