#!/usr/bin/env python3
"""One guarded observation-precondition update; never a controller patch."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
sys.dont_write_bytecode=True
from combined_study import HERE,REPLACEMENT,ordinary,require,digest,strict_json,checkpoint


def payload():
    m=strict_json((HERE/'measurement_manifest.json').read_bytes())
    require(set(m['files'])=={REPLACEMENT},'Unexpected install scope')
    item=m['files'][REPLACEMENT];raw=ordinary(HERE,item['payload']).read_bytes()
    require(digest(raw)==item['after_sha256'],'Changed payload');compile(raw,REPLACEMENT,'exec')
    return item,raw


def helpers(root):
    # Reuse the previously qualified publication and heartbeat/test-runner helpers.
    base=root/'tools/mujoco_step43';sys.path.insert(0,str(base))
    spec=importlib.util.spec_from_file_location('step45_publication_helpers',base/'install.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def check(root):
    item,raw=payload();old=ordinary(root,REPLACEMENT).read_bytes();sha=digest(old)
    require(sha in (item['before_sha256'],item['after_sha256']),'Unexpected current scorer; preserve user edits')
    return old,sha==item['after_sha256']


def preflight(root,h):
    # The old reference suite checks its historical receipt with old files still
    # in place. The unchanged metric suite then executes the staged new scorer.
    h.run_test([sys.executable,'-B',str(root/'tools/mujoco_step44/test_joint_timeline.py'),'--project',str(root)],root)
    with tempfile.TemporaryDirectory(prefix='.step45-preflight-',dir=ordinary(root,'data')) as td:
        stage=Path(td)
        for p in (root/'tools/mujoco_step44').iterdir():
            if p.is_file() and p.suffix in ('.py','.json','.sh','.md'):
                require(not p.is_symlink(),'Symlink preflight input');shutil.copyfile(p,stage/p.name)
        (stage/'timeline_metrics.py').write_bytes(payload()[1])
        h.run_test([sys.executable,'-B',str(stage/'test_timeline_metrics.py'),'--project',str(root)],root)
        h.run_test([sys.executable,'-B',str(HERE/'test_combined.py'),'--project',str(root),'--measurement-dir',str(stage)],root)
    print('STEP45_PREFLIGHT_PASS (reference and artificial traces; not native motion)',flush=True)


def apply(root,write=True):
    rawroot=Path(root);require(not rawroot.is_symlink(),'Symlink root refused');root=rawroot.resolve()
    old,done=check(root);*_,snapshots=checkpoint(root,installed=done,recordings=False)
    if done:
        print('STEP45_RELATIVE_OBSERVATION_ALREADY_INSTALLED',flush=True);return None
    h=helpers(root);preflight(root,h)
    for p,b in snapshots.items():require(Path(p).read_bytes()==b,'Input changed during preflight: '+p)
    require(check(root)==(old,False),'Scorer changed during preflight')
    if not write:print('STEP45_CHECK_ONLY_PASS',flush=True);return None
    backup=ordinary(root,'data/source_backups/step45-relative-observation-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    backup.mkdir(parents=True,exist_ok=False);h.publish(backup/REPLACEMENT,old)
    h.publish(backup/'measurement_manifest.json',(HERE/'measurement_manifest.json').read_bytes())
    new=payload()[1];path=ordinary(root,REPLACEMENT)
    try:
        require(path.read_bytes()==old,'Scorer changed before publication')
        h.publish(path,new,replace=True);require(check(root)[1],'Installed scorer mismatch')
    except BaseException:
        if path.is_file() and not path.is_symlink() and path.read_bytes()==new:h.publish(path,old,replace=True)
        else:print('Preserved later user edit during rollback:',path,file=sys.stderr,flush=True)
        raise
    print('Installed:',REPLACEMENT,flush=True);print('Checkpoint:',backup,flush=True)
    print('STEP45_RELATIVE_OBSERVATION_INSTALLED',flush=True);return backup


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--apply',action='store_true');g.add_argument('--check',action='store_true')
    args=p.parse_args()
    try:apply(args.project,args.apply)
    except Exception as error:raise SystemExit('STEP45_INSTALL_STOP: '+str(error)) from None

if __name__=='__main__':main()
