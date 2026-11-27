"""Guarded publication tests on isolated copies; no Blender or native physics."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
from common import HERE, CHANGED, RECEIPT, strict_json, checkpoint_inputs, sha, publish, safe_path
import install

p=argparse.ArgumentParser(add_help=False);p.add_argument('--project',default='.')
a,remaining=p.parse_known_args();PROJECT=Path(a.project).resolve()

class Publication(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='step51-publication-');self.root=Path(self.tmp.name)
        cp=json.loads((HERE/'checkpoint.json').read_bytes())
        files=set(json.loads((HERE/'runtime.json').read_bytes()))
        files.update(cp[k] for k in ('report','canonical_file','model_file','stage_source','previous_inspection_report'))
        for rel in files:
            dest=self.root/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,dest)
        for rel,item in install.specification()['files'].items():
            dest=self.root/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(HERE/item['fixture'],dest)
        self.before={str(p.relative_to(self.root)):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
    def tearDown(self):self.tmp.cleanup()
    def test_valid_before_state(self):self.assertEqual(install.check(self.root)[0],'before')
    def test_exact_backups_receipt_and_only_two_changes(self):
        backup=install.commit(self.root)
        self.assertEqual(install.check(self.root)[0],'after')
        changed=[rel for rel,b in self.before.items() if (self.root/rel).read_bytes()!=b]
        self.assertEqual(set(changed),set(CHANGED))
        for rel in CHANGED:self.assertEqual((self.root/backup/rel).read_bytes(),self.before[rel])
    def test_repeat_check_does_not_rewrite_receipt(self):
        install.commit(self.root);before={str(p.relative_to(self.root)):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(install.check(self.root)[0],'after')
        self.assertEqual(before,{str(p.relative_to(self.root)):p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
    def test_unrecognized_importer_edit_preserved(self):
        path=self.root/CHANGED[0];path.write_bytes(b'operator edit')
        with self.assertRaises(ValueError):install.commit(self.root)
        self.assertEqual(path.read_bytes(),b'operator edit')
    def test_unrecognized_renderer_edit_preserved(self):
        path=self.root/'src/render_scene.py';path.write_bytes(b'operator edit')
        with self.assertRaises(ValueError):install.check(self.root)
        self.assertEqual(path.read_bytes(),b'operator edit')
    def test_mixed_migration_refused(self):
        m=install.specification();rel=CHANGED[0];shutil.copyfile(HERE/m['files'][rel]['payload'],self.root/rel)
        with self.assertRaisesRegex(ValueError,'Mixed'):install.check(self.root)
    def test_receipt_conflict_before_replacement(self):
        publish(self.root/RECEIPT,b'operator receipt')
        with self.assertRaises(ValueError):install.commit(self.root)
        self.assertEqual((self.root/CHANGED[0]).read_bytes(),self.before[CHANGED[0]])
    def test_source_symlink_refused(self):
        path=self.root/CHANGED[0];raw=path.read_bytes();path.unlink();target=self.root/'foreign.py';target.write_bytes(raw);path.symlink_to(target)
        with self.assertRaises(ValueError):install.check(self.root)
    def test_source_parent_symlink_refused(self):
        src=self.root/'src';src.rename(self.root/'src-real');src.symlink_to(self.root/'src-real',target_is_directory=True)
        with self.assertRaises(ValueError):install.check(self.root)
    def test_failed_second_replacement_rolls_back_first(self):
        calls=[]
        def replace(source,dest):
            calls.append(str(dest))
            if len(calls)==2:raise OSError('constructed publication failure')
            os.replace(source,dest)
        with self.assertRaises(OSError):install.commit(self.root,operation=replace)
        for rel in CHANGED:self.assertEqual((self.root/rel).read_bytes(),self.before[rel])
        self.assertFalse((self.root/RECEIPT).exists())
    def test_rollback_preserves_concurrent_edit(self):
        calls=[]
        def replace(source,dest):
            calls.append(str(dest))
            if len(calls)==2:
                (self.root/CHANGED[0]).write_bytes(b'concurrent edit');raise OSError('constructed failure')
            os.replace(source,dest)
        with self.assertRaises(OSError):install.commit(self.root,operation=replace)
        self.assertEqual((self.root/CHANGED[0]).read_bytes(),b'concurrent edit')
    def test_modified_backup_refused(self):
        backup=install.commit(self.root);(self.root/backup/CHANGED[0]).write_bytes(b'changed')
        with self.assertRaises(ValueError):install.check(self.root)
    def test_missing_receipt_refused(self):
        install.commit(self.root);(self.root/RECEIPT).unlink()
        with self.assertRaises(ValueError):install.check(self.root)
    def test_changed_checkpoint_stops_before_backup(self):
        cp=json.loads((HERE/'checkpoint.json').read_bytes());(self.root/cp['report']).write_bytes(b'changed')
        with self.assertRaises(ValueError):install.commit(self.root)
        self.assertFalse((self.root/'data/source_backups').exists())

if __name__=='__main__':unittest.main(argv=[sys.argv[0]]+remaining,verbosity=2)
