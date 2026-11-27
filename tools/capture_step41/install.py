#!/usr/bin/env python3
"""Extend the existing Step 40 capture engine; no second renderer or source rebuild.

Create exact backups before three replacements. Preflight runs against a staged
runtime and isolated constructed fixtures. Rollback is best effort and hash-guarded;
this is not a multi-file transaction. Use only one writer.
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
import time

HERE=Path(__file__).resolve().parent
TARGET='tools/capture_step40'
MODIFIED=('capture.py','capture_core.py','verify.py')
ADDED=('capture_schedule.py','sequence_preview.py','sequence_player.js')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def require(test,message):
    if not test:raise ValueError(message)
def path(root,relative):
    rel=Path(relative);require(not rel.is_absolute() and '..' not in rel.parts,'Bad project path')
    p=root
    for part in rel.parts:
        p/=part;require(not p.is_symlink(),f'Symlink refused: {p}')
    p.resolve().relative_to(root)
    return p

def check(root):
    baseline=json.loads((HERE/'baseline.json').read_text())
    payload=json.loads((HERE/'payload_manifest.json').read_text())
    require(set(payload)==set(MODIFIED+ADDED),'Unexpected payload inventory')
    for name,digest in payload.items():
        require(sha(path(HERE,'payload/'+name))==digest,'Package payload changed: '+name)
    for name,digest in baseline.items():
        if name not in MODIFIED:
            p=path(root,TARGET+'/'+name);require(p.is_file() and sha(p)==digest,'Original capture file changed: '+name)
    new=all(path(root,TARGET+'/'+n).is_file() and sha(path(root,TARGET+'/'+n))==h for n,h in payload.items())
    if new:return 'installed',baseline,payload
    for name in MODIFIED:
        p=path(root,TARGET+'/'+name);require(p.is_file() and sha(p)==baseline[name],
            'Capture engine differs from expected Step 40 baseline: '+name+'; preserve local edits')
    for name in ADDED:require(not path(root,TARGET+'/'+name).exists(),'Addition already occupied: '+name)
    return 'baseline',baseline,payload


def run_test(command, label):
    print('Preflight: '+label,flush=True)
    with subprocess.Popen(command,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'}) as proc:
        started=time.monotonic()
        while True:
            try:rc=proc.wait(timeout=15);break
            except subprocess.TimeoutExpired:
                elapsed=time.monotonic()-started
                print(f'STEP41_PREFLIGHT_RUNNING {label} elapsed={elapsed:.0f}s; no verdict yet',flush=True)
                if elapsed>1800:
                    proc.terminate()
                    try:proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                    raise RuntimeError('Preflight budget exhausted; no installation')
        require(rc==0,'Preflight failed: '+label+'; project files not replaced')


def preflight(root):
    with tempfile.TemporaryDirectory(prefix='dancemotion-sequence-preflight-') as d:
        runtime=Path(d)/'capture_step40';runtime.mkdir()
        for name in json.loads((HERE/'baseline.json').read_text()):
            shutil.copyfile(path(root,TARGET+'/'+name),runtime/name)
        for name in MODIFIED+ADDED:shutil.copyfile(HERE/'payload'/name,runtime/name)
        run_test([sys.executable,'-B',str(runtime/'test_capture.py'),'--project',str(root)],'49 inherited capture tests')
        run_test([sys.executable,'-B',str(HERE/'test_sequence.py'),'--project',str(root),'--runtime',str(runtime)],'sequence boundary tests')


def commit(root,baseline,payload, *, replace=os.replace):
    # Recheck after potentially long tests, before touching existing tool files.
    state,_,_=check(root);require(state=='baseline','Project changed during preflight')
    backup=path(root,'data/source_backups/step41-sequence-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    backup.mkdir(parents=True,exist_ok=False)
    receipt={'status':'INSTALLING','backed_up':{},'installed':{},'schema':'dancemotion.sequence_install.v1'}
    for name in MODIFIED:
        source=path(root,TARGET+'/'+name);raw=source.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==baseline[name],'Concurrent source change before backup')
        with (backup/name).open('xb') as f:f.write(raw)
        receipt['backed_up'][TARGET+'/'+name]=baseline[name]
    journal=backup/'receipt.json';journal.write_text(json.dumps(receipt,indent=2)+'\n')
    written=[]
    try:
        for name in MODIFIED+ADDED:
            dest=path(root,TARGET+'/'+name)
            if name in MODIFIED:require(sha(dest)==baseline[name],'Concurrent source edit: '+name)
            else:require(not dest.exists(),'Concurrent addition: '+name)
            raw=(HERE/'payload'/name).read_bytes()
            if name in ADDED:
                with dest.open('xb') as f:f.write(raw)
                written.append(name)
            else:
                fd,temp=tempfile.mkstemp(prefix='.step41-',dir=dest.parent)
                try:
                    with os.fdopen(fd,'wb') as f:f.write(raw)
                    replace(temp,dest);written.append(name)
                finally:
                    if Path(temp).exists():Path(temp).unlink()
            require(sha(dest)==payload[name],'Installed byte mismatch: '+name)
            receipt['installed'][TARGET+'/'+name]=payload[name]
        receipt['status']='STEP41_CAPTURE_SCHEDULE_INSTALLED'
        journal.write_text(json.dumps(receipt,indent=2)+'\n')
    except BaseException:
        conflicts=[]
        for name in reversed(written):
            dest=path(root,TARGET+'/'+name)
            if not dest.exists() or sha(dest)!=payload[name]:conflicts.append(name);continue
            if name in ADDED:dest.unlink()
            else:
                fd,temp=tempfile.mkstemp(prefix='.step41-rollback-',dir=dest.parent)
                try:
                    with os.fdopen(fd,'wb') as f:f.write((backup/name).read_bytes())
                    os.replace(temp,dest)
                finally:
                    if Path(temp).exists():Path(temp).unlink()
        receipt['status']='INSTALL_FAILED';receipt['rollback_conflicts_preserved']=conflicts
        journal.write_text(json.dumps(receipt,indent=2)+'\n')
        raise
    return backup


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.');p.add_argument('--apply',action='store_true')
    args=p.parse_args();root=Path(args.project).expanduser().resolve()
    state,baseline,payload=check(root)
    if state=='installed':
        print('STEP41_CAPTURE_SCHEDULE_ALREADY_INSTALLED (exact payload match)',flush=True);return
    preflight(root)
    if not args.apply:print('STEP41_PREFLIGHT_PASS; no files installed',flush=True);return
    backup=commit(root,baseline,payload)
    print('Backup: '+str(backup),flush=True)
    print('STEP41_CAPTURE_SCHEDULE_INSTALLED',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        print('STEP41_INSTALL_STOP: '+str(e),flush=True);raise
