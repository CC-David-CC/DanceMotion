"""Guarded, backed-up camera-sampling migration. No native execution here."""
from __future__ import annotations
import os,shutil,subprocess,sys,tempfile
from datetime import datetime,timezone
from pathlib import Path
from dm57_common import *
RECEIPT='data/step57_camera_sampling_installation.json'

def specification():return strict((HERE/'migration.json').read_bytes())

def state(root):
    m=specification();states=[]
    for rel,item in m['files'].items():
        p=safe(root,rel,False);h=sha(p) if p.is_file() else None
        require(h in (item['before'],item['after']),'Unrecognized source edit, preserved: '+rel)
        states.append('after' if h==item['after'] else 'before')
    require(len(set(states))==1,'Mixed migration; preserve files and inspect backups')
    receipt=safe(root,RECEIPT,False)
    if states[0]=='after':
        require(receipt.exists(),'Missing installation receipt')
        d=strict(receipt.read_bytes());require(d['migration']==m,'Conflicting installation receipt')
        for rel,item in m['files'].items():
            if item['before'] is not None:require(sha(safe(root,d['backup_directory']+'/'+rel))==item['before'],'Backup changed')
    else:require(not receipt.exists(),'Installation receipt already occupied')
    return states[0]

def replace(path,raw):
    fd,tmp=tempfile.mkstemp(prefix='.step57-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(raw)
        os.replace(tmp,path)
    finally:
        if Path(tmp).exists():Path(tmp).unlink()

def staged(root,stage):
    # Only explicit accepted inputs/runtime sources, never the native .blend.
    cp=strict((HERE/'checkpoint.json').read_bytes())
    runtime=strict((HERE/'runtime.json').read_bytes())
    recheck(root,runtime)
    for rel in set(cp['files'])|set(runtime)|{r for r,x in specification()['files'].items() if x['before'] is not None}:
        p=stage/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(safe(root,rel),p)
    for rel,item in specification()['files'].items():
        p=stage/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((HERE/item['payload']).read_bytes())

def preflight(root):
    with tempfile.TemporaryDirectory(prefix='dancemotion-step57-preflight-') as temp:
        stage=Path(temp);staged(root,stage)
        subprocess.run([sys.executable,'-B',str(HERE/'test_step57.py'),'--project',str(stage)],cwd=stage,check=True)
        subprocess.run([sys.executable,'-B',str(HERE/'test_installation.py')],cwd=stage,check=True)
        for rel in ('tools/capture_step40/test_capture.py','tools/capture_step41/test_sequence.py'):
            subprocess.run([sys.executable,'-B',str(stage/rel),'--project',str(stage)],cwd=stage,check=True)
    print('STEP57_PREFLIGHT_PASS (constructed native witnesses; no Blender execution)',flush=True)

def commit(root):
    require(state(root)=='before','Project changed before installation');m=specification()
    relbackup='data/source_backups/step57-camera-sampling-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup=safe(root,relbackup,False);backup.mkdir(parents=True,exist_ok=False)
    for rel,item in m['files'].items():
        if item['before'] is not None:
            p=backup/rel;p.parent.mkdir(parents=True,exist_ok=True);publish(p,safe(root,rel).read_bytes())
            require(sha(p)==item['before'],'Concurrent source change')
    publish(backup/'migration.json',m);written=[]
    try:
        for rel,item in m['files'].items():
            p=safe(root,rel,False);require((sha(p) if p.is_file() else None)==item['before'],'Concurrent source edit: '+rel)
            raw=(HERE/item['payload']).read_bytes();require(digest(raw)==item['after'],'Payload changed')
            if item['before'] is None:publish(p,raw)
            else:replace(p,raw)
            written.append(rel)
        publish(safe(root,RECEIPT,False),{'status':'STEP57_CAMERA_SAMPLING_INSTALLED','migration':m,
                'backup_directory':relbackup,'semantics':'Per-file guarded replacement; best-effort rollback, no concurrent writer guarantee.'})
    except BaseException:
        for rel in reversed(written):
            p=safe(root,rel,False);item=m['files'][rel]
            if not p.is_file() or sha(p)!=item['after']:continue
            if item['before'] is None:p.unlink()
            else:replace(p,(backup/rel).read_bytes())
        raise
    require(state(root)=='after','Post-installation binding failed')
    return relbackup

def install(root):
    package_check();checkpoint(root)
    if state(root)=='after':
        print('STEP57_ALREADY_INSTALLED (sources and exact backups verified)',flush=True);return
    preflight(root);checkpoint(root);backup=commit(root)
    print('STEP57_CAMERA_SAMPLING_INSTALLED',flush=True);print('Backup: '+str(root/backup),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');a=p.parse_args();install(Path(a.project).resolve())
