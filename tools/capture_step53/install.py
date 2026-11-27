#!/usr/bin/env python3
"""Guarded shared capture-lighting boundary; exact backups and create-only receipt."""
from __future__ import annotations
import argparse,os,shutil,subprocess,sys,tempfile,time
from datetime import datetime,timezone
from pathlib import Path
from common import HERE,REPLACED,ADDED,RECEIPT,require,safe,sha,strict_json,publish,encoded,verify_package,checkpoint


def specification():
    m=strict_json((HERE/'migration.json').read_bytes())
    require(set(m['files'])==set(REPLACED)|set(ADDED),'Migration scope changed')
    for rel,item in m['files'].items():
        require(sha(safe(HERE,item['payload'],True))==item['after'],'Payload changed: '+rel)
        if rel in REPLACED:require(sha(safe(HERE,item['fixture'],True))==item['before'],'Before fixture changed: '+rel)
        else:require(item['before'] is None,'New file has unexpected predecessor')
    return m


def check(root):
    m=specification();runtime=strict_json((HERE/'runtime.json').read_bytes())
    for rel,h in runtime.items():require(sha(safe(root,rel,True))==h,'Unrecognized runtime edit: '+rel)
    states=[]
    for rel,item in m['files'].items():
        path=safe(root,rel);h=sha(path) if path.is_file() else None
        require((h is not None or not path.exists()) and h in (item['before'],item['after']),
                'Unrecognized source; preserve it: '+rel)
        states.append('before' if h==item['before'] else 'after')
    require(len(set(states))==1,'Mixed source migration; preserve files')
    rp=safe(root,RECEIPT)
    if states[0]=='before':require(not rp.exists(),'Receipt occupied before migration');return 'before',m
    r=strict_json(safe(root,RECEIPT,True).read_bytes())
    require(r.get('migration')==m and r.get('status')=='STEP53_LIGHTING_BOUNDARY_INSTALLED','Receipt mismatch')
    for rel in REPLACED:require(sha(safe(root,r['backup_directory']+'/'+rel,True))==m['files'][rel]['before'],'Backup mismatch')
    return 'after',m


def run_test(cmd,label):
    print('STEP53_PREFLIGHT '+label,flush=True)
    with subprocess.Popen(cmd,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'}) as p:
        start=time.monotonic()
        while True:
            try:rc=p.wait(timeout=15);break
            except subprocess.TimeoutExpired:
                elapsed=time.monotonic()-start;print(f'STEP53_PREFLIGHT_RUNNING {label} elapsed={elapsed:.0f}s',flush=True)
                if elapsed>1800:
                    p.terminate()
                    try:p.wait(timeout=5)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
                    raise RuntimeError('Preflight budget exceeded: '+label)
    require(rc==0,'Preflight failed: '+label+'; no project source migration committed')


def preflight(root):
    cp=checkpoint(root);runtime=strict_json((HERE/'runtime.json').read_bytes());m=specification()
    with tempfile.TemporaryDirectory(prefix='dancemotion-step53-preflight-') as tmp:
        stage=Path(tmp)
        for rel in set(cp['files'])|set(runtime)|set(REPLACED):
            p=stage/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(safe(root,rel,True),p)
        for rel,item in m['files'].items():
            p=stage/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((HERE/item['payload']).read_bytes())
        run_test([sys.executable,'-B',str(HERE/'test_lighting.py'),'--project',str(stage)],'lighting request/invariance/comparison')
        run_test([sys.executable,'-B',str(HERE/'test_installation.py'),'--project',str(root)],'guarded source installation')
        for rel,extra in [('tools/capture_step40/test_capture.py',['--project',str(stage)]),
                          ('tools/capture_step41/test_sequence.py',['--project',str(stage)]),
                          ('tests/test_scene_contract.py',[]),('tests/test_inspection_scene.py',[])]:
            run_test([sys.executable,'-B',str(stage/rel),*extra],'unchanged '+rel)
    print('STEP53_PREFLIGHT_PASS (constructed native witnesses, no Blender execution)',flush=True)


def replace(dest,raw,operation=os.replace):
    fd,tmp=tempfile.mkstemp(prefix='.step53-',dir=dest.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(raw)
        operation(tmp,dest)
    finally:
        if Path(tmp).exists():Path(tmp).unlink()


def commit(root,operation=os.replace):
    state,m=check(root);require(state=='before','Project changed before publication');checkpoint(root)
    relbackup='data/source_backups/step53-lighting-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup=safe(root,relbackup);backup.mkdir(parents=True,exist_ok=False)
    for rel in REPLACED:
        dest=backup/rel;dest.parent.mkdir(parents=True,exist_ok=True);source=safe(root,rel,True)
        require(sha(source)==m['files'][rel]['before'],'Concurrent source edit');publish(dest,source.read_bytes())
    journal={'status':'INSTALLING','migration':m,'backup_directory':relbackup};publish(backup/'journal.json',journal)
    written=[]
    try:
        for rel,item in m['files'].items():
            dest=safe(root,rel);h=sha(dest) if dest.is_file() else None
            require(h==item['before'],'Concurrent edit before write: '+rel)
            raw=(HERE/item['payload']).read_bytes()
            if item['before'] is None:publish(dest,raw)
            else:replace(dest,raw,operation)
            written.append(rel);require(sha(dest)==item['after'],'Installed bytes differ')
        publish(safe(root,RECEIPT),{'status':'STEP53_LIGHTING_BOUNDARY_INSTALLED','migration':m,
                'backup_directory':relbackup,'semantics':'Per-file guarded replacement and best-effort rollback; no transaction or concurrency lock.'})
    except BaseException:
        conflicts=[]
        for rel in reversed(written):
            dest=safe(root,rel);item=m['files'][rel]
            if not dest.is_file() or sha(dest)!=item['after']:conflicts.append(rel);continue
            if item['before'] is None:dest.unlink()
            else:replace(dest,(backup/rel).read_bytes())
        journal.update(status='INSTALLATION_FAILED',concurrent_edits_preserved=conflicts)
        (backup/'journal.json').write_bytes(encoded(journal));raise
    journal['status']='STEP53_LIGHTING_BOUNDARY_INSTALLED';(backup/'journal.json').write_bytes(encoded(journal))
    return relbackup


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--apply',action='store_true');a=p.parse_args()
    root=Path(a.project).expanduser().resolve();verify_package();checkpoint(root);state,_=check(root)
    if state=='after':print('STEP53_ALREADY_INSTALLED (sources, receipt and backups verified)',flush=True);return
    preflight(root)
    if a.apply:
        backup=commit(root);print('STEP53_LIGHTING_BOUNDARY_INSTALLED',flush=True);print('Backup: '+str(root/backup),flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:print('STEP53_INSTALL_STOP: '+str(e),flush=True);raise
