"""Constructed filesystem/orchestration checks; no native engine execution."""
from pathlib import Path
import argparse,importlib.util,json,sys,tempfile,unittest
from unittest import mock
from zipfile import ZipFile
from dm59_common import *
import dm59_binding,dm59_verify
spec=importlib.util.spec_from_file_location('dm59_workflow_under_test',HERE/'workflow.py')
wf=importlib.util.module_from_spec(spec);spec.loader.exec_module(wf)

class Publication(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        (self.root/'data').mkdir();(self.root/'renders').mkdir()
    def tearDown(self):self.temp.cleanup()
    def occupy(self,rel):
        p=safe(self.root,rel,False)
        if rel.endswith('.zip'):p.write_bytes(b'preserve')
        else:p.mkdir(parents=True);(p/'sentinel').write_bytes(b'preserve')
        with self.assertRaises(ValueError):guard(self.root)
        self.assertEqual((p if p.is_file() else p/'sentinel').read_bytes(),b'preserve')
    def test_data_output_occupied(self):self.occupy(WORK)
    def test_view_output_occupied(self):self.occupy(VIEW)
    def test_return_output_occupied(self):self.occupy(RETURN)
    def test_symlink_output_rejected(self):
        safe(self.root,WORK,False).symlink_to(self.root/'data',target_is_directory=True)
        with self.assertRaises(ValueError):guard(self.root)
    def test_guard_before_any_dependency(self):
        safe(self.root,WORK,False).mkdir()
        with mock.patch.object(wf.shutil,'which') as native:
            with self.assertRaises(ValueError):wf.run(self.root)
        native.assert_not_called()
    def fixture(self,status='ORACLE_OBSTRUCTION_SEQUENCE_VERIFIED'):
        safe(self.root,WORK,False).mkdir();safe(self.root,VIEW,False).mkdir()
        rel=WORK+'/fixture.json';publish(safe(self.root,rel,False),{'scope':'constructed publication fixture'})
        publish(safe(self.root,WORK+'/report.json',False),{'status':status,'output_sha256':{rel:sha(safe(self.root,rel))}})
        return rel
    def package(self):
        with mock.patch.object(wf,'checkpoint',return_value={}):wf.return_packet(self.root)
    def test_return_archive_bytes_hashes_match(self):
        rel=self.fixture();self.package()
        with ZipFile(safe(self.root,RETURN)) as z:
            manifest=strict(z.read('return_manifest.json'))
            self.assertEqual(z.read(rel),safe(self.root,rel).read_bytes())
            for name,h in manifest['files'].items():self.assertEqual(digest(z.read(name)),h)
    def test_changed_verified_file_rejected(self):
        rel=self.fixture();safe(self.root,rel).write_bytes(b'changed')
        with self.assertRaises(ValueError):self.package()
        self.assertFalse(safe(self.root,RETURN,False).exists())
    def test_return_failurefile_refused(self):
        self.fixture();publish(safe(self.root,WORK+'/failure.json',False),{'error':'fixture'})
        with self.assertRaises(ValueError):self.package()
    def test_return_not_overwritten(self):
        self.fixture();self.package();before=sha(safe(self.root,RETURN))
        with self.assertRaises(ValueError):self.package()
        self.assertEqual(sha(safe(self.root,RETURN)),before)
    def test_return_unverified_status_refused(self):
        self.fixture('STOP')
        with self.assertRaises(ValueError):self.package()
    def test_verifier_rejects_failed_run(self):
        safe(self.root,WORK,False).mkdir();publish(safe(self.root,WORK+'/native_failure.json',False),{'error':'fixture'})
        with mock.patch.object(dm59_verify,'package_check') as package:
            with self.assertRaises(ValueError):dm59_verify.verify(self.root,True)
        package.assert_not_called()
    def test_native_failure_blocks_success_preserves_partial(self):
        old=self.root/'prior.txt';old.write_bytes(b'immutable fixture')
        calls=[]
        def invoke(root,args):
            calls.append([str(a) for a in args])
            if any(str(a).endswith('dm59_native.py') for a in args):raise RuntimeError('Constructed native boundary stop')
        with mock.patch.object(wf,'package_check'),mock.patch.object(wf,'checkpoint',return_value={}),\
             mock.patch.object(wf,'bind',return_value={}),mock.patch.object(dm59_binding,'inputs',return_value={}),\
             mock.patch.object(wf.shutil,'which',return_value='/fixture/blender'),\
             mock.patch.object(wf.subprocess,'check_output',return_value='Blender 5.0.1'),\
             mock.patch.object(dm59_verify,'make_plan',return_value={'scope':'constructed workflow fixture'}),\
             mock.patch.object(wf,'call',side_effect=invoke):
            with self.assertRaises(RuntimeError):wf.run(self.root)
        self.assertTrue(safe(self.root,WORK+'/plan.json').is_file())
        self.assertEqual(read(self.root,WORK+'/failure.json')['status'],'STEP59_EXECUTION_FAILED')
        self.assertFalse(safe(self.root,RETURN,False).exists());self.assertFalse(safe(self.root,WORK+'/report.json',False).exists())
        self.assertEqual(old.read_bytes(),b'immutable fixture')
        self.assertFalse(any(any(a.endswith('dm59_verify.py') for a in call) for call in calls))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.parse_args()
    print('Constructed file/publication/native-stop controls; no native Blender execution.',flush=True)
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Publication))
    if not r.wasSuccessful():raise SystemExit(1)
    print('STEP59_WORKFLOW_CONTRACTS_PASS tests='+str(r.testsRun))
