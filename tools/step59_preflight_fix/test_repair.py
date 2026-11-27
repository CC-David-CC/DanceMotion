"""Repair publication safety. Constructed package copies; no Blender execution."""
from pathlib import Path
import importlib.util
import tempfile
import unittest
from unittest import mock
import json
import sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('step59_preflight_repair',HERE/'apply.py')
repair=importlib.util.module_from_spec(spec);spec.loader.exec_module(repair)


class RepairSafety(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for folder in ('src','data','tools','renders',repair.TARGET):(self.root/folder).mkdir(parents=True,exist_ok=True)
        self.before={};self.after={};self.payload={}
        for name in repair.CHANGED:
            old=('old '+name).encode();new=('new '+name).encode()
            (self.root/repair.TARGET/name).write_bytes(old)
            self.before[name]=repair.digest(old);self.after[name]=repair.digest(new);self.payload[name]=new
        untouched=self.root/repair.TARGET/'measurement.py';untouched.write_bytes(b'never changed')
        self.before['measurement.py']=self.after['measurement.py']=repair.digest(untouched.read_bytes())
        self.migration={'schema':'constructed repair test','changed':list(repair.CHANGED),'before':self.before,'after':self.after}
        self.p1=mock.patch.object(repair,'load_revision',return_value=(self.migration,self.payload));self.p1.start();self.addCleanup(self.p1.stop)
        self.p2=mock.patch.object(repair,'stage_tests');self.stage=self.p2.start();self.addCleanup(self.p2.stop)
    def current(self):return repair.inventory(self.root/repair.TARGET)
    def test_exact_backup_and_scope(self):
        receipt=repair.apply(self.root)
        self.assertEqual(self.current(),self.after)
        for name in repair.CHANGED:
            p=self.root/receipt['backup_directory']/name;self.assertEqual(repair.digest(p.read_bytes()),self.before[name])
        self.assertEqual((self.root/repair.TARGET/'measurement.py').read_bytes(),b'never changed')
    def test_second_apply_verifies_receipt_without_replacing(self):
        receipt=repair.apply(self.root);self.stage.reset_mock();again=repair.apply(self.root)
        self.assertEqual(receipt,again);self.stage.assert_not_called();self.assertEqual(self.current(),self.after)
    def test_unknown_edit_is_preserved(self):
        p=self.root/repair.TARGET/'workflow.py';p.write_bytes(b'operator edit')
        with self.assertRaises(ValueError):repair.apply(self.root)
        self.assertEqual(p.read_bytes(),b'operator edit');self.stage.assert_not_called()
    def test_partial_installation_refused(self):
        (self.root/repair.TARGET/'test_step59.py').write_bytes(self.payload['test_step59.py'])
        before=self.current()
        with self.assertRaises(ValueError):repair.apply(self.root)
        self.assertEqual(self.current(),before)
    def test_extra_file_preserved(self):
        (self.root/repair.TARGET/'user_notes.txt').write_text('keep')
        with self.assertRaises(ValueError):repair.apply(self.root)
        self.assertEqual((self.root/repair.TARGET/'user_notes.txt').read_text(),'keep')
    def test_symlink_refused(self):
        path=self.root/repair.TARGET/'workflow.py';path.unlink();outside=self.root/'outside';outside.write_bytes(b'outside')
        path.symlink_to(outside)
        with self.assertRaises(ValueError):repair.apply(self.root)
        self.assertEqual(outside.read_bytes(),b'outside')
    def test_occupied_measurement_refused(self):
        p=self.root/repair.OUTPUTS[0];p.mkdir();(p/'evidence').write_bytes(b'keep')
        with self.assertRaises(ValueError):repair.apply(self.root)
        self.assertEqual(self.current(),self.before);self.assertEqual((p/'evidence').read_bytes(),b'keep')
    def test_preflight_failure_changes_nothing(self):
        self.stage.side_effect=RuntimeError('constructed failed staging')
        with self.assertRaises(RuntimeError):repair.apply(self.root)
        self.assertEqual(self.current(),self.before);self.assertFalse((self.root/repair.RECEIPT).exists())
        self.assertFalse((self.root/'data/source_backups').exists())
    def test_check_only_changes_nothing(self):
        repair.apply(self.root,False);self.assertEqual(self.current(),self.before)
        self.assertFalse((self.root/repair.RECEIPT).exists())
    def test_receipt_collision_refused(self):
        p=self.root/repair.RECEIPT;p.write_bytes(b'keep receipt')
        with self.assertRaises(ValueError):repair.apply(self.root)
        self.assertEqual(p.read_bytes(),b'keep receipt');self.assertEqual(self.current(),self.before)
    def test_backup_corruption_rejected_on_repeat(self):
        r=repair.apply(self.root);(self.root/r['backup_directory']/'workflow.py').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):repair.apply(self.root)
        self.assertEqual(self.current(),self.after)
    def test_rollback_restores_only_owned_replacements(self):
        original=repair.replace_guarded;calls=0
        def fail(path,expected,raw):
            nonlocal calls
            calls+=1
            if calls==3:raise OSError('constructed publication error')
            original(path,expected,raw)
        with mock.patch.object(repair,'replace_guarded',side_effect=fail):
            with self.assertRaises(OSError):repair.apply(self.root)
        self.assertEqual(self.current(),self.before);self.assertFalse((self.root/repair.RECEIPT).exists())
    def test_rollback_preserves_concurrent_edit(self):
        original=repair.replace_guarded;calls=0
        changed=self.root/repair.TARGET/repair.CHANGED[0]
        def fail(path,expected,raw):
            nonlocal calls
            calls+=1
            if calls==3:
                changed.write_bytes(b'new operator edit');raise OSError('constructed publication error')
            original(path,expected,raw)
        with mock.patch.object(repair,'replace_guarded',side_effect=fail):
            with self.assertRaises(OSError):repair.apply(self.root)
        self.assertEqual(changed.read_bytes(),b'new operator edit')
        self.assertEqual(repair.digest((self.root/repair.TARGET/repair.CHANGED[1]).read_bytes()),self.before[repair.CHANGED[1]])
    def test_payload_hash_validation_still_enforced(self):
        # Independently exercise the real loader against the shipped payload.
        self.p1.stop();m,p=repair.load_revision()
        self.assertEqual(set(p),set(repair.CHANGED));self.assertEqual(m['schema'],'dancemotion.step59.preflight_repair.v1')
    def test_replace_stages_on_destination_filesystem(self):
        path=self.root/'source';path.write_bytes(b'old')
        require_dir=path.parent
        original=repair.tempfile.NamedTemporaryFile
        def check(*args,**kwargs):
            self.assertEqual(kwargs['dir'],require_dir)
            return original(*args,**kwargs)
        with mock.patch.object(repair.tempfile,'NamedTemporaryFile',side_effect=check):
            repair.replace_guarded(path,repair.digest(b'old'),b'new')
        self.assertEqual(path.read_bytes(),b'new')

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not result.wasSuccessful():raise SystemExit(1)
    print('STEP59_REPAIR_SAFETY_TESTS_PASS tests='+str(result.testsRun))
