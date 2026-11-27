"""Isolated migration safety tests; no renderer or project dataset required."""
import copy,tempfile,unittest
from pathlib import Path
from unittest import mock
import dm62_install as install
from dm62_common import *

class Install(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name);self.spec=read(HERE,'migration.json')
        for rel,item in self.spec['files'].items():
            p=self.root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(safe(HERE,item['fixture']).read_bytes())
        (self.root/'data').mkdir()
    def test_initial_state(self):self.assertEqual(install.state(self.root),'before')
    def test_commit_and_exact_backups(self):
        backup=install.commit(self.root)
        self.assertEqual(install.state(self.root),'after')
        for rel,item in self.spec['files'].items():self.assertEqual(sha(safe(self.root,rel)),item['after']);self.assertEqual(sha(safe(self.root,backup+'/'+rel)),item['before'])
    def test_second_commit_refused(self):
        install.commit(self.root)
        with self.assertRaises(ValueError):install.commit(self.root)
    def test_unknown_edit_preserved(self):
        rel=next(iter(self.spec['files']));safe(self.root,rel).write_bytes(b'operator change')
        with self.assertRaises(ValueError):install.state(self.root)
        self.assertEqual(safe(self.root,rel).read_bytes(),b'operator change')
    def test_partial_install_refused(self):
        rel,item=next(iter(self.spec['files'].items()));safe(self.root,rel).write_bytes(safe(HERE,item['payload']).read_bytes())
        with self.assertRaises(ValueError):install.state(self.root)
    def test_receipt_required(self):
        install.commit(self.root);safe(self.root,RECEIPT).unlink()
        with self.assertRaises(ValueError):install.state(self.root)
    def test_backup_corruption_rejected(self):
        backup=install.commit(self.root);rel=next(iter(self.spec['files']));safe(self.root,backup+'/'+rel).write_bytes(b'bad')
        with self.assertRaises(ValueError):install.state(self.root)
    def test_receipt_conflict_rejected(self):
        install.commit(self.root);doc=read(self.root,RECEIPT);doc['migration']['schema']='wrong';safe(self.root,RECEIPT).write_bytes(encoded(doc))
        with self.assertRaises(ValueError):install.state(self.root)
    def test_receipt_occupied_before_migration(self):
        publish(safe(self.root,RECEIPT,False),{})
        with self.assertRaises(ValueError):install.state(self.root)
    def test_source_symlink_refused(self):
        rel=next(iter(self.spec['files']));p=safe(self.root,rel);raw=p.read_bytes();p.unlink();other=self.root/'other';other.write_bytes(raw);p.symlink_to(other)
        with self.assertRaises(ValueError):install.state(self.root)
    def test_payload_hashes(self):
        for item in self.spec['files'].values():self.assertEqual(sha(safe(HERE,item['payload'])),item['after']);self.assertEqual(sha(safe(HERE,item['fixture'])),item['before'])
    def test_failure_rolls_back_own_changes(self):
        original=install.replace;count=0
        def injected(p,b):
            nonlocal count
            count+=1
            if count==2:raise OSError('injected write failure')
            return original(p,b)
        with mock.patch('dm62_install.replace',side_effect=injected):
            with self.assertRaises(OSError):install.commit(self.root)
        for rel,item in self.spec['files'].items():self.assertEqual(sha(safe(self.root,rel)),item['before'])
        self.assertFalse(safe(self.root,RECEIPT,False).exists())

if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False)
    if not result.result.wasSuccessful():raise SystemExit(1)
    print('STEP62_INSTALLATION_TESTS_PASS tests='+str(result.result.testsRun))
