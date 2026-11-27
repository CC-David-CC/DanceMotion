#!/usr/bin/env python3
"""Guarded two-file reference/scoring extension; no controller or runner edit."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
sys.dont_write_bytecode=True
from asymmetric_study import ordinary, require, digest, strict_json, checkpoint
HERE=Path(__file__).resolve().parent


def payloads():
    manifest=strict_json((HERE/'reference_manifest.json').read_bytes())
    require(set(manifest['files'])=={'tools/mujoco_step38/arm_reference.py',
             'tools/mujoco_step38/motion_measurements.py'},'Unexpected install scope')
    data={}
    for rel,item in manifest['files'].items():
        p=ordinary(HERE,item['payload']);raw=p.read_bytes()
        require(digest(raw)==item['after_sha256'],'Payload digest mismatch: '+rel)
        compile(raw,rel,'exec');data[rel]=raw
    return manifest,data


def check(root):
    manifest,data=payloads();old={};states=[]
    for rel,item in manifest['files'].items():
        p=ordinary(root,rel);raw=p.read_bytes();sha=digest(raw);old[rel]=raw
        require(sha in (item['before_sha256'],item['after_sha256']),'Changed source: '+rel)
        states.append(sha==item['after_sha256'])
    require(all(states) or not any(states),'Partial source transition; stop for reconciliation')
    return old,all(states)


def preflight(root):
    manifest,data=payloads()
    with tempfile.TemporaryDirectory(prefix='.step42-preflight-',dir=ordinary(root,'data')) as td:
        stage=Path(td)
        for p in ordinary(root,'tools/mujoco_step38').iterdir():
            if p.is_file() and p.suffix in ('.py','.json','.sh'):
                require(not p.is_symlink(),'Symlink reference input');shutil.copyfile(p,stage/p.name)
        for rel,raw in data.items():(stage/Path(rel).name).write_bytes(raw)
        commands=[(stage/'test_moving_reference.py',['--project',str(root)]),
                  (stage/'test_recorded_motion.py',['--project',str(root)]),
                  (HERE/'test_asymmetric.py',['--project',str(root),'--reference-dir',str(stage)])]
        for script,args in commands:
            print('Preflight:',script.name,flush=True)
            subprocess.run([sys.executable,'-B',str(script),*args],cwd=root,check=True,timeout=1800)
    print('STEP42_PREFLIGHT_PASS (reference/recording tests; not native physics)',flush=True)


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
    # Check the previously accepted chain before imports or staged execution.
    *_,snapshots=checkpoint(root,'after' if done else 'before')
    preflight(root)
    for p,raw in snapshots.items():require(Path(p).read_bytes()==raw,'Input changed during preflight: '+p)
    require(check(root)==(old,done),'Source changed during preflight')
    if not write:print('STEP42_CHECK_ONLY_PASS',flush=True);return None
    if done:print('STEP42_REFERENCE_ALREADY_INSTALLED',flush=True);return None
    manifest,data=payloads()
    backup=ordinary(root,'data/source_backups/step42-reference-scope-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    backup.mkdir(parents=True,exist_ok=False)
    for rel,raw in old.items():publish(backup/rel,raw)
    publish(backup/'reference_manifest.json',(HERE/'reference_manifest.json').read_bytes())
    written=[]
    try:
        for rel,raw in data.items():
            p=ordinary(root,rel);require(p.read_bytes()==old[rel],'Source changed before replacement: '+rel)
            publish(p,raw,replace=True);written.append(rel);print('Installed:',rel,flush=True)
        require(check(root)[1],'Installed payload mismatch')
    except BaseException:
        for rel in reversed(written):
            p=ordinary(root,rel)
            if p.is_file() and p.read_bytes()==data[rel]:publish(p,old[rel],replace=True)
            else:print('Preserved later edit during rollback:',rel,file=sys.stderr,flush=True)
        raise
    print('Checkpoint:',backup,flush=True)
    print('STEP42_REFERENCE_SCOPE_INSTALLED',flush=True)
    return backup


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--apply',action='store_true');group.add_argument('--check',action='store_true')
    args=p.parse_args()
    try:apply(args.project,args.apply)
    except Exception as error:raise SystemExit('STEP42_INSTALL_STOP: '+str(error)) from None

if __name__=='__main__':main()
