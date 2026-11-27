#!/usr/bin/env python3
"""One guarded reference-placement update; no controller/model/runner changes."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
sys.dont_write_bytecode=True
from lower_study import HERE,REPLACEMENT,ordinary,require,digest,strict_json,checkpoint


def payload():
    m=strict_json((HERE/'placement_manifest.json').read_bytes())
    require(set(m['files'])=={REPLACEMENT},'Unexpected install scope')
    item=m['files'][REPLACEMENT];raw=ordinary(HERE,item['payload']).read_bytes()
    require(digest(raw)==item['after_sha256'],'Changed payload');compile(raw,REPLACEMENT,'exec')
    return item,raw


def helpers(root):
    base=root/'tools/mujoco_step43';sys.path.insert(0,str(base))
    spec=importlib.util.spec_from_file_location('step46_publication_helpers',base/'install.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def check(root):
    item,raw=payload();old=ordinary(root,REPLACEMENT).read_bytes();sha=digest(old)
    require(sha in (item['before_sha256'],item['after_sha256']),'Unexpected current timeline; preserve user edits')
    return old,sha==item['after_sha256']


def preflight(root,h):
    with tempfile.TemporaryDirectory(prefix='.step46-preflight-',dir=ordinary(root,'data')) as td:
        stage=Path(td)
        for p in (root/'tools/mujoco_step44').iterdir():
            if p.is_file() and p.suffix in ('.py','.json','.sh','.md'):
                require(not p.is_symlink(),'Symlink preflight input');shutil.copyfile(p,stage/p.name)
        (stage/'joint_timeline.py').write_bytes(payload()[1])
        # The unchanged reference class tests do not assert historical receipts
        # against intentionally newer code. Checkpoint integrity is handled above.
        h.run_test([sys.executable,'-B',str(stage/'test_joint_timeline.py'),'--project',str(root),'TimelineTests'],root)
        h.run_test([sys.executable,'-B',str(stage/'test_timeline_metrics.py'),'--project',str(root)],root)
        h.run_test([sys.executable,'-B',str(HERE/'test_lower_body.py'),'--project',str(root),'--reference-dir',str(stage)],root)
    print('STEP46_PREFLIGHT_PASS (reference and constructed traces; not native motion)',flush=True)


def apply(root,write=True):
    rawroot=Path(root);require(not rawroot.is_symlink(),'Symlink root refused');root=rawroot.resolve()
    old,done=check(root);*_,snapshots=checkpoint(root,installed=done,recordings=False)
    if done:
        print('STEP46_REFERENCE_PLACEMENT_ALREADY_INSTALLED',flush=True);return None
    h=helpers(root);preflight(root,h)
    for p,b in snapshots.items():require(Path(p).read_bytes()==b,'Input changed during preflight: '+p)
    require(check(root)==(old,False),'Timeline changed during preflight')
    if not write:print('STEP46_CHECK_ONLY_PASS',flush=True);return None
    backup=ordinary(root,'data/source_backups/step46-reference-placement-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    backup.mkdir(parents=True,exist_ok=False);h.publish(backup/REPLACEMENT,old)
    h.publish(backup/'placement_manifest.json',(HERE/'placement_manifest.json').read_bytes())
    new=payload()[1];path=ordinary(root,REPLACEMENT)
    try:
        require(path.read_bytes()==old,'Timeline changed before publication')
        h.publish(path,new,replace=True);require(check(root)[1],'Installed timeline mismatch')
    except BaseException:
        if path.is_file() and not path.is_symlink() and path.read_bytes()==new:h.publish(path,old,replace=True)
        else:print('Preserved later user edit during rollback:',path,file=sys.stderr,flush=True)
        raise
    print('Installed:',REPLACEMENT,flush=True);print('Checkpoint:',backup,flush=True)
    print('STEP46_REFERENCE_PLACEMENT_INSTALLED',flush=True);return backup


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--apply',action='store_true');g.add_argument('--check',action='store_true')
    a=p.parse_args()
    try:apply(a.project,a.apply)
    except Exception as e:raise SystemExit('STEP46_INSTALL_STOP: '+str(e)) from None

if __name__=='__main__':main()
