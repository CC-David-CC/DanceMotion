"""Three-file framing-contract migration; exact backups, guarded replacements."""
from __future__ import annotations
import os,shutil,subprocess,sys,tempfile
from datetime import datetime,timezone
from dm62_common import *


def state(root):
    spec=read(HERE,'migration.json');states=[]
    for rel,item in spec['files'].items():
        actual=sha(safe(root,rel));require(actual in (item['before'],item['after']),'Unrecognized source edit; preserved: '+rel)
        states.append('after' if actual==item['after'] else 'before')
    require(len(set(states))==1,'Mixed installation; preserve sources and inspect backups')
    receipt=safe(root,RECEIPT,False)
    if states[0]=='after':
        require(receipt.is_file(),'Migrated sources require their installation receipt')
        doc=read(root,RECEIPT);require(doc['migration']==spec,'Migration receipt conflict')
        for rel,item in spec['files'].items():require(sha(safe(root,doc['backup_directory']+'/'+rel))==item['before'],'Backup differs: '+rel)
    else:require(not receipt.exists(),'Migration receipt already occupied')
    return states[0]


def replace(path,raw):
    fd,name=tempfile.mkstemp(prefix='.step62-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(raw)
        os.replace(name,path)
    finally:
        if Path(name).exists():Path(name).unlink()


def commit(root):
    require(state(root)=='before','Source changed before commit');spec=read(HERE,'migration.json')
    backup='data/source_backups/step62-camera-domain-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    safe(root,backup,False).mkdir(parents=True,exist_ok=False)
    for rel,item in spec['files'].items():
        p=safe(root,backup+'/'+rel,False);p.parent.mkdir(parents=True,exist_ok=True);publish(p,safe(root,rel).read_bytes())
        require(sha(p)==item['before'],'Concurrent edit before backup')
    publish(safe(root,backup+'/migration.json',False),spec);written=[]
    try:
        for rel,item in spec['files'].items():
            p=safe(root,rel);require(sha(p)==item['before'],'Concurrent source change: '+rel)
            raw=safe(HERE,item['payload']).read_bytes();require(digest(raw)==item['after'],'Payload changed')
            replace(p,raw);written.append(rel)
        publish(safe(root,RECEIPT,False),{'status':'STEP62_FRAMING_CONTRACT_INSTALLED','migration':spec,'backup_directory':backup,
                'semantics':'Guarded per-file replacements; best-effort rollback, no multi-file atomicity or concurrent writer lock.'})
    except BaseException:
        for rel in reversed(written):
            p=safe(root,rel);item=spec['files'][rel]
            if sha(p)==item['after']:replace(p,safe(root,backup+'/'+rel).read_bytes())
        raise
    require(state(root)=='after','Installed state differs');return backup


def staged(root,dest):
    # Independent copies: /tmp may be another filesystem; never hardlink accepted inputs.
    for rel in read(HERE,'checkpoint.json')['files']:
        p=dest/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(safe(root,rel),p)
    for rel,item in read(HERE,'migration.json')['files'].items():
        (dest/rel).write_bytes(safe(HERE,item['payload']).read_bytes())


def install(root):
    package_check();checkpoint(root)
    if state(root)=='after':
        print('STEP62_ALREADY_INSTALLED (receipt and backups verified)',flush=True);return
    with tempfile.TemporaryDirectory(prefix='dancemotion-step62-preflight-') as td:
        dest=Path(td);staged(root,dest)
        subprocess.run([sys.executable,'-B',str(HERE/'test_step62.py'),'--project',str(dest)],cwd=dest,check=True)
        subprocess.run([sys.executable,'-B',str(HERE/'test_install.py')],cwd=dest,check=True)
        for rel in ('tools/capture_step40/test_capture.py','tools/capture_step41/test_sequence.py'):
            subprocess.run([sys.executable,'-B',str(dest/rel),'--project',str(dest)],cwd=dest,check=True)
    print('STEP62_PREFLIGHT_PASS (constructed RGB/native witnesses; no native render)',flush=True)
    checkpoint(root);backup=commit(root)
    print('STEP62_FRAMING_CONTRACT_INSTALLED\nBackup: '+str(root/backup),flush=True)
