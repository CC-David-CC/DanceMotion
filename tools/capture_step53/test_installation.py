"""Isolated installer tests using real source payloads and small constructed receipts."""
import argparse,copy,json,os,shutil,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import common
import install as inst
p=argparse.ArgumentParser(add_help=False);p.add_argument('--project',default='.');a,rest=p.parse_known_args()

class Installation(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)/'project';self.root.mkdir()
        self.pkg=Path(self.tmp.name)/'package';self.pkg.mkdir()
        for n in ('migration.json',):shutil.copyfile(common.HERE/n,self.pkg/n)
        for n in ('payload','fixtures'):shutil.copytree(common.HERE/n,self.pkg/n)
        self.m=json.loads((self.pkg/'migration.json').read_bytes())
        for rel,item in self.m['files'].items():
            if item['before'] is not None:
                p=self.root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((self.pkg/item['fixture']).read_bytes())
        (self.root/'src').mkdir();(self.root/'src/keep.py').write_bytes(b'KEEP\n');(self.root/'data').mkdir();(self.root/'data/accepted.json').write_bytes(b'{"constructed":true}\n')
        (self.pkg/'runtime.json').write_bytes(common.encoded({'src/keep.py':common.sha(self.root/'src/keep.py')}))
        (self.pkg/'checkpoint.json').write_bytes(common.encoded({'files':{'data/accepted.json':common.sha(self.root/'data/accepted.json')}}))
        self.patch1=patch.object(inst,'HERE',self.pkg);self.patch2=patch.object(common,'HERE',self.pkg)
        self.patch1.start();self.patch2.start();self.before=self.hashes()
    def tearDown(self):self.patch2.stop();self.patch1.stop();self.tmp.cleanup()
    def hashes(self):return {str(p.relative_to(self.root)):common.sha(p) for p in self.root.rglob('*') if p.is_file()}
    def test_before_state(self):self.assertEqual(inst.check(self.root)[0],'before')
    def test_exact_backups_and_installed_bytes(self):
        back=inst.commit(self.root)
        for rel,item in self.m['files'].items():
            self.assertEqual(common.sha(self.root/rel),item['after'])
            if item['before']:self.assertEqual(common.sha(self.root/back/rel),item['before'])
        self.assertEqual(inst.check(self.root)[0],'after')
    def test_unrelated_source_unchanged(self):
        inst.commit(self.root);self.assertEqual((self.root/'src/keep.py').read_bytes(),b'KEEP\n')
    def test_repeat_check_makes_no_new_backup(self):
        inst.commit(self.root);before=self.hashes();inst.check(self.root);self.assertEqual(before,self.hashes())
    def test_foreign_source_edit_preserved(self):
        path=self.root/common.REPLACED[0];path.write_text('OPERATOR EDIT')
        with self.assertRaises(ValueError):inst.commit(self.root)
        self.assertEqual(path.read_text(),'OPERATOR EDIT')
    def test_added_file_collision_rejected(self):
        path=self.root/common.ADDED[0];path.write_text('FOREIGN')
        with self.assertRaises(ValueError):inst.commit(self.root)
        self.assertEqual(path.read_text(),'FOREIGN')
    def test_symlink_refused(self):
        path=self.root/common.REPLACED[0];path.unlink();path.symlink_to(self.root/'src/keep.py')
        with self.assertRaises(ValueError):inst.check(self.root)
    def test_bad_receipt_rejected(self):
        inst.commit(self.root);(self.root/common.RECEIPT).write_bytes(b'{}')
        with self.assertRaises(ValueError):inst.check(self.root)
    def test_mixed_state_rejected(self):
        rel=common.REPLACED[0];(self.root/rel).write_bytes((self.pkg/self.m['files'][rel]['payload']).read_bytes())
        with self.assertRaises(ValueError):inst.check(self.root)
    def test_failure_rolls_back_own_changes(self):
        calls=[]
        def op(src,dst):
            calls.append(dst)
            if len(calls)==2:raise OSError('constructed failure')
            os.replace(src,dst)
        with self.assertRaises(OSError):inst.commit(self.root,operation=op)
        for rel,h in self.before.items():self.assertEqual(common.sha(self.root/rel),h)
        self.assertFalse((self.root/common.ADDED[0]).exists());self.assertFalse((self.root/common.RECEIPT).exists())
    def test_concurrent_operator_edit_not_rolled_back(self):
        calls=[]
        def op(src,dst):
            calls.append(dst)
            if len(calls)==2:
                (self.root/common.REPLACED[0]).write_text('CONCURRENT EDIT');raise OSError('stop')
            os.replace(src,dst)
        with self.assertRaises(OSError):inst.commit(self.root,operation=op)
        self.assertEqual((self.root/common.REPLACED[0]).read_text(),'CONCURRENT EDIT')
    def test_changed_checkpoint_stops_before_writes(self):
        (self.root/'data/accepted.json').write_bytes(b'changed')
        with self.assertRaises(ValueError):inst.commit(self.root)
        self.assertFalse((self.root/'data/source_backups').exists())
    def test_changed_payload_refused(self):
        (self.pkg/'payload/capture.py').write_bytes(b'changed')
        with self.assertRaises(ValueError):inst.check(self.root)
    def test_path_escape_refused(self):
        with self.assertRaises(ValueError):common.safe(self.root,'../outside')
    def test_create_only_publication(self):
        p=self.root/'data/test';common.publish(p,b'first')
        with self.assertRaises(FileExistsError):common.publish(p,b'second')
        self.assertEqual(p.read_bytes(),b'first')

if __name__=='__main__':unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
