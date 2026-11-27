#!/usr/bin/env python3
"""Guarded two-file source migration. Exact backups, no dependency installation."""
from __future__ import annotations
import argparse,datetime,os,subprocess,sys,tempfile
from pathlib import Path
sys.dont_write_bytecode=True
from checkpoint import HERE,REPLACEMENTS,require,strict,digest,ordinary,save_new,load,unchanged,package_check


def install(root,run_tests=True):
    root=Path(root).resolve();package_check();rev=strict((HERE/'revision.json').read_bytes())
    states={rel:digest(ordinary(root,rel).read_bytes()) for rel in REPLACEMENTS}
    before=all(states[k]==rev['files'][k]['before'] for k in states)
    after=all(states[k]==rev['files'][k]['after'] for k in states)
    require(before or after,'Sources are neither the accepted version nor this exact migration; preserve changes')
    receipt=ordinary(root,'data/step49_runner_installation.json')
    if after:
        require(receipt.is_file(),'Updated sources lack installation receipt')
        saved=strict(receipt.read_bytes());require(saved['migration']==rev,'Installation receipt mismatch')
        for rel,x in rev['files'].items():
            backup=ordinary(root,saved['backup_directory']+'/'+rel)
            require(digest(backup.read_bytes())==x['before'],'Exact backup missing/changed')
        load(root,True)
        print('STEP49_CONTROLLER_BOUNDARY_INSTALLED (existing verified installation)',flush=True);return
    require(not receipt.exists(),'Installation receipt already exists with old/mixed sources')
    bound=load(root,False)
    if run_tests:
        subprocess.run([sys.executable,'-B',str(HERE/'test_balance.py'),'--project',str(root)],check=True)
    unchanged(bound.snapshot)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    relbackup='data/source_backups/step49-controller-boundary-'+stamp
    backup=ordinary(root,relbackup);backup.mkdir(parents=True,exist_ok=False)
    original={k:ordinary(root,k).read_bytes() for k in REPLACEMENTS}
    written=[]
    try:
        for rel in REPLACEMENTS:
            src=ordinary(root,rel);data=ordinary(HERE,rev['files'][rel]['payload']).read_bytes()
            dest=backup/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:f.write(original[rel])
            require(src.read_bytes()==original[rel],'Concurrent source change before publication')
            fd,tmp=tempfile.mkstemp(prefix='.step49-',dir=src.parent)
            try:
                with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
                os.chmod(tmp,src.stat().st_mode & 0o777)
                require(src.read_bytes()==original[rel],'Concurrent source change at publication')
                os.replace(tmp,src);written.append(rel)
            finally:
                if os.path.exists(tmp):os.unlink(tmp)
        save_new(receipt,{'schema':'dancemotion.step49.installation.v1','migration':rev,'backup_directory':relbackup})
    except BaseException:
        # Best-effort rollback only for our exact bytes, never erase another writer.
        for rel in reversed(written):
            src=ordinary(root,rel)
            if digest(src.read_bytes())==rev['files'][rel]['after']:src.write_bytes(original[rel])
        raise
    print('STEP49_CONTROLLER_BOUNDARY_INSTALLED',flush=True);print('Backup:',backup,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');a=p.parse_args()
    try:install(a.project)
    except Exception as e:raise SystemExit('STEP49_INSTALL_STOP: '+str(e)) from e
