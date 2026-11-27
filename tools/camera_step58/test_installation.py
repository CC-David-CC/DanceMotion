"""Isolated installation safety cases; no native engine."""
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from dm58_common import *
import dm58_install as installer

class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.spec=read(HERE,'migration.json')
        for rel in self.spec['files']:
            p=self.root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((HERE/'fixtures'/Path(rel).name).read_bytes())
        (self.root/'data').mkdir()
    def tearDown(self):self.temp.cleanup()
    def test_initial_state(self):self.assertEqual(installer.state(self.root),'before')
    def test_exact_backups_and_receipt(self):
        backup=installer.commit(self.root);self.assertEqual(installer.state(self.root),'after')
        for rel,v in self.spec['files'].items():self.assertEqual(sha(self.root/rel),v['after']);self.assertEqual(sha(self.root/backup/rel),v['before'])
    def test_unknown_edit_preserved(self):
        p=self.root/next(iter(self.spec['files']));p.write_text('operator edit')
        with self.assertRaises(ValueError):installer.commit(self.root)
        self.assertEqual(p.read_text(),'operator edit')
    def test_mixed_state_rejected(self):
        rel,v=next(iter(self.spec['files'].items()));(self.root/rel).write_bytes(safe(HERE,v['payload']).read_bytes())
        with self.assertRaises(ValueError):installer.state(self.root)
    def test_repeat_commit_rejected(self):
        installer.commit(self.root)
        with self.assertRaises(ValueError):installer.commit(self.root)
    def test_missing_receipt_rejected(self):
        installer.commit(self.root);(self.root/RECEIPT).unlink()
        with self.assertRaises(ValueError):installer.state(self.root)
    def test_conflicting_receipt_rejected(self):
        installer.commit(self.root);d=read(self.root,RECEIPT);d['migration']['schema']='foreign';(self.root/RECEIPT).write_bytes(encoded(d))
        with self.assertRaises(ValueError):installer.state(self.root)
    def test_changed_backup_rejected(self):
        backup=installer.commit(self.root);p=self.root/backup/next(iter(self.spec['files']));p.write_text('corrupt')
        with self.assertRaises(ValueError):installer.state(self.root)
    def test_source_symlink_rejected(self):
        p=self.root/next(iter(self.spec['files']));p.unlink();p.symlink_to('/tmp/foreign')
        with self.assertRaises(ValueError):installer.state(self.root)
    def test_existing_receipt_before_changes_rejected(self):
        publish(self.root/RECEIPT,{'foreign':True})
        with self.assertRaises(ValueError):installer.commit(self.root)
    def test_second_write_failure_rolls_back_first(self):
        real=installer.replace;calls=[]
        def fail(path,raw):
            calls.append(path)
            if len(calls)==2:raise OSError('injected write failure')
            return real(path,raw)
        with patch.object(installer,'replace',side_effect=fail):
            with self.assertRaises(OSError):installer.commit(self.root)
        for rel,v in self.spec['files'].items():self.assertEqual(sha(self.root/rel),v['before'])
        self.assertFalse((self.root/RECEIPT).exists())
    def test_unrelated_file_untouched(self):
        p=self.root/'data/keep';p.write_bytes(b'old evidence');installer.commit(self.root);self.assertEqual(p.read_bytes(),b'old evidence')

if __name__=='__main__':unittest.main(verbosity=2)
