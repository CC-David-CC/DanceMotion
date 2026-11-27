"""Source migration safety checks in isolated temporary directories."""
from pathlib import Path
import tempfile,unittest
from unittest.mock import patch
import dm57_install as inst
from dm57_common import *

class Installation(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='dm57-install-contract-');self.root=Path(self.temp.name)
        for rel,item in inst.specification()['files'].items():
            if item['before'] is not None:
                p=self.root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((HERE/'fixtures'/Path(rel).name).read_bytes())
        (self.root/'data').mkdir()
    def tearDown(self):self.temp.cleanup()
    def test_clean_before(self):self.assertEqual(inst.state(self.root),'before')
    def test_exact_backups(self):
        backup=inst.commit(self.root);self.assertEqual(inst.state(self.root),'after')
        for rel,item in inst.specification()['files'].items():
            self.assertEqual(sha(self.root/rel),item['after'])
            if item['before'] is not None:self.assertEqual(sha(self.root/backup/rel),item['before'])
    def test_unrecognized_edit_preserved(self):
        p=self.root/'tools/capture_step40/capture.py';p.write_text('# custom edit')
        with self.assertRaises(ValueError):inst.commit(self.root)
        self.assertEqual(p.read_text(),'# custom edit')
    def test_mixed_installation_rejected(self):
        rel,item=next(iter(inst.specification()['files'].items()));(self.root/rel).write_bytes((HERE/item['payload']).read_bytes())
        with self.assertRaises(ValueError):inst.state(self.root)
    def test_foreign_addition_preserved(self):
        p=self.root/'tools/capture_step40/capture_cameras.py';p.write_text('# custom addition')
        with self.assertRaises(ValueError):inst.state(self.root)
        self.assertEqual(p.read_text(),'# custom addition')
    def test_source_symlink_refused(self):
        p=self.root/'tools/capture_step40/capture.py';p.unlink();p.symlink_to(self.root/'tools/capture_step40/capture_core.py')
        with self.assertRaises(ValueError):inst.state(self.root)
    def test_receipt_occupied(self):
        (self.root/inst.RECEIPT).write_text('{}')
        with self.assertRaises(ValueError):inst.commit(self.root)
    def test_missing_receipt_after_stops(self):
        inst.commit(self.root);(self.root/inst.RECEIPT).unlink()
        with self.assertRaises(ValueError):inst.state(self.root)
    def test_bad_backup_rejected(self):
        backup=inst.commit(self.root);(self.root/backup/'tools/capture_step40/capture.py').write_text('bad')
        with self.assertRaises(ValueError):inst.state(self.root)
    def test_failure_restores_only_own_writes(self):
        original=inst.replace;calls=[]
        def fault(p,raw):
            calls.append(p)
            if len(calls)==2:raise OSError('injected disk failure')
            original(p,raw)
        with patch.object(inst,'replace',fault):
            with self.assertRaises(OSError):inst.commit(self.root)
        self.assertEqual(inst.state(self.root),'before')
    def test_payload_change_stops(self):
        # A corrupt declared digest is rejected rather than installing those bytes.
        m=inst.specification();m['files']['tools/capture_step40/capture.py']['after']='0'*64
        with patch.object(inst,'specification',lambda:m):
            with self.assertRaises(ValueError):inst.commit(self.root)
    def test_output_write_is_create_only(self):
        p=self.root/'data/occupied.json';publish(p,{'a':1});before=p.read_bytes()
        with self.assertRaises(FileExistsError):publish(p,{'a':2})
        self.assertEqual(p.read_bytes(),before)

if __name__=='__main__':unittest.main(verbosity=2)
