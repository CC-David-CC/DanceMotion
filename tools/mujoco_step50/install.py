#!/usr/bin/env python3
"""Guarded three-file clock generalization. No controller/solver/gain retuning."""
from __future__ import annotations
import argparse,os,signal,subprocess,sys,tempfile,time
from datetime import datetime,timezone
from pathlib import Path
sys.dont_write_bytecode=True
from whole_checkpoint import HERE,RECEIPT,REPLACEMENTS,require,digest,strict,ordinary,save_new,package_check,load,unchanged


def payloads():
    migration=strict((HERE/'migration.json').read_bytes())
    require(set(migration['files'])==set(REPLACEMENTS),'Unexpected source replacement')
    data={}
    for rel,item in migration['files'].items():
        raw=ordinary(HERE,item['payload']).read_bytes()
        require(digest(raw)==item['after'],'Payload hash mismatch');compile(raw,rel,'exec');data[rel]=raw
    return migration,data


def current(root):
    migration,data=payloads();old={};states=[]
    for rel,item in migration['files'].items():
        raw=ordinary(root,rel).read_bytes();h=digest(raw)
        require(h in (item['before'],item['after']),'Changed source; preserve edits: '+rel)
        old[rel]=raw;states.append(h==item['after'])
    require(all(states) or not any(states),'Partial source migration; preserve and reconcile it first')
    return old,all(states)


def publish(path,raw,replace=False):
    require(not path.is_symlink(),'Symlink publication refused')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        if replace:os.replace(tmp,path)
        else:os.link(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)


def transition(root,checkpoint):
    """Publish one declared transition with exact backups and best-effort rollback."""
    migration,data=payloads();old,done=current(root)
    require(not done,'Transition already present')
    receipt_path=ordinary(root,RECEIPT);require(not receipt_path.exists(),'Installation receipt already exists')
    unchanged(checkpoint.snapshot)
    backup_rel='data/source_backups/step50-reference-clock-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup=ordinary(root,backup_rel);backup.mkdir(parents=True,exist_ok=False)
    for rel,raw in old.items():publish(ordinary(root,backup_rel+'/'+rel),raw)
    publish(backup/'migration.json',(HERE/'migration.json').read_bytes())
    committed=[]
    try:
        for rel,raw in data.items():
            path=ordinary(root,rel);require(path.read_bytes()==old[rel],'Concurrent source edit before publication')
            publish(path,raw,replace=True);committed.append(rel)
        require(current(root)[1],'Published source mismatch')
        receipt={'schema':'dancemotion.step50.clock_installation.v1','migration':migration,'backup_directory':backup_rel,
                 'semantics':'Per-file guarded replacement with best-effort rollback, not an atomic multi-file transaction or filesystem lock.'}
        save_new(receipt_path,receipt)
    except BaseException:
        for rel in reversed(committed):
            path=ordinary(root,rel)
            if path.read_bytes()==data[rel]:publish(path,old[rel],replace=True)
            else:print('Preserved concurrent edit during rollback:',rel,file=sys.stderr)
        raise
    return backup


def run_test(root):
    for filename,arguments in (('test_publication.py',[]),('test_whole_body.py',['--project',str(root)])):
        command=[sys.executable,'-u','-B',str(root/'tools/mujoco_step50'/filename),*arguments]
        began=time.monotonic();process=subprocess.Popen(command,cwd=root,start_new_session=True)
        try:
            while process.poll() is None:
                try:process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    elapsed=time.monotonic()-began
                    print(f'STEP50_PREFLIGHT_RUNNING {filename} elapsed={elapsed:.0f}s; no verdict yet',flush=True)
                    require(elapsed<1800,'Step50 staged contract test time budget exhausted')
            require(process.returncode==0,'Step50 staged contract tests failed: '+filename)
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL);process.wait()


def apply(root,write=True):
    rawroot=Path(root);require(not rawroot.is_symlink(),'Symlink root refused');root=rawroot.resolve()
    require(HERE.is_relative_to(root) and HERE.relative_to(root).parts[:1]==('tools',),'Extract inside project tools')
    package_check();old,done=current(root);cp=load(root,installed=done)
    if done:
        print('STEP50_REFERENCE_CLOCK_ALREADY_INSTALLED',flush=True);return None
    # Fresh project copy contains only the actual dependencies consumed by this
    # package, never a VENV, unrelated workspace, giant renders, or old fall traces.
    with tempfile.TemporaryDirectory(prefix='.step50-preflight-',dir=ordinary(root,'data')) as td:
        stage=Path(td)
        for p,raw in cp.snapshot.items():
            path=Path(p);require(path.is_relative_to(root),'Preflight input outside project')
            target=stage/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
        # Stage the exact migration before testing in an isolated process.
        staged_cp=load(stage,installed=False)
        transition(stage,staged_cp)
        run_test(stage)
    unchanged(cp.snapshot);require(current(root)==(old,False),'Source changed during preflight')
    print('STEP50_PREFLIGHT_PASS (reference/scoring/cold-start tests; no new physics)',flush=True)
    if not write:return None
    backup=transition(root,cp);load(root,installed=True)
    print('STEP50_REFERENCE_CLOCK_INSTALLED',flush=True);print('Backup:',backup,flush=True);return backup

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project',default='.')
    mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--apply',action='store_true');mode.add_argument('--check',action='store_true')
    args=parser.parse_args()
    try:apply(args.project,args.apply)
    except Exception as exc:raise SystemExit('STEP50_INSTALL_STOP: '+str(exc)) from exc
