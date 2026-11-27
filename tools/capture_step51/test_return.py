"""Returned-artifact checks with actual poses but explicitly constructed images/native bytes."""
from __future__ import annotations
import copy
import contextlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile
import test_pipeline as fixture
from common import HERE, RECEIPT, strict_json, checkpoint_inputs, sha, publish, encoded
import workflow as w


class ReturnPacket(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.ConstructedCapture.setUpClass()
        cls.f=fixture.ConstructedCapture
        r=cls.f.root
        # Constructed publication metadata, used only by this isolated artifact test.
        publish(r/'data/step51/plan.json',{'test_fixture':'constructed native evidence'})
        publish(r/RECEIPT,{'test_fixture':'publication tested separately'})
        proc=subprocess.run([sys.executable,'-B',str(fixture.PROJECT/'tools/capture_step40/verify.py'),
                             '--project',str(r),'--output-name',w.CAPTURE],capture_output=True,text=True)
        if proc.returncode:raise RuntimeError(proc.stdout+proc.stderr)
        cls.verify_output=proc.stdout
    @classmethod
    def tearDownClass(cls):fixture.ConstructedCapture.tearDownClass()
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='step51-return-test-');self.root=Path(self.tmp.name)/'project'
        shutil.copytree(self.f.root,self.root)
    def tearDown(self):self.tmp.cleanup()
    def make(self):
        _,inputs=checkpoint_inputs(self.root)
        # Do not print native-looking success markers during a constructed test.
        with contextlib.redirect_stdout(io.StringIO()):
            return w.package_result(self.root,self.f.cp,inputs,fixture.core,self.f.native,self.f.receipt)
    def test_standalone_original_verifier_accepts_complete_constructed_contract(self):
        self.assertIn('FIXED_CAMERA_SEQUENCE_VERIFIED',self.verify_output)
        report=strict_json((self.root/'data'/w.CAPTURE/'report.json').read_bytes())
        self.assertEqual(report['images'],100);self.assertEqual(report['image_joint_projection_checks'],3200)
    def test_complete_packet_hashes_and_source_bytes_preserved(self):
        before={str(p.relative_to(self.root)):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        result=self.make();self.assertEqual(result['canonical_samples_preserved'],1401)
        with ZipFile(self.root/w.RETURN) as z:
            m=strict_json(z.read('return_manifest.json'))
            self.assertEqual(set(z.namelist()),set(m['files'])|{'return_manifest.json'})
            self.assertNotIn(w.BLEND,z.namelist())
            self.assertEqual(sum(n.endswith('.png') for n in z.namelist()),100)
            for rel,h in m['files'].items():self.assertEqual(fixture.core.sha_bytes(z.read(rel)),h)
            self.assertEqual(z.read(self.f.cp['canonical_file']),before[self.f.cp['canonical_file']])
            self.assertEqual(z.read(w.SOURCE),before[w.SOURCE])
        for rel,raw in before.items():self.assertEqual((self.root/rel).read_bytes(),raw)
    def test_changed_image_rejected_before_success_publication(self):
        path=self.root/self.f.manifest['images'][1]['path'];path.write_bytes(b'corrupt')
        with self.assertRaises(ValueError):self.make()
        self.assertFalse((self.root/w.RETURN).exists());self.assertFalse((self.root/'data/step51/report.json').exists())
    def test_changed_annotations_rejected(self):
        path=self.root/'data'/w.CAPTURE/'annotations.json';path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaises(ValueError):self.make()
    def test_changed_recording_source_rejected(self):
        path=self.root/self.f.cp['canonical_file'];path.write_bytes(path.read_bytes()+b'change')
        with self.assertRaises(ValueError):self.make()
    def test_incomplete_capture_report_rejected(self):
        path=self.root/'data'/w.CAPTURE/'report.json';v=strict_json(path.read_bytes());v['images']=99;path.write_bytes(encoded(v))
        with self.assertRaises(ValueError):self.make()
    def test_other_trial_cannot_replace_selected_scene(self):
        path=self.root/w.INSPECTION_REPORT;v=strict_json(path.read_bytes());v['recorded_motion']['trial']='whole_right_1000hz';path.write_bytes(encoded(v))
        with self.assertRaises(ValueError):w.verify_inspection(self.root,self.f.cp,self.f.clip)
    def test_native_camera_movement_rejected(self):
        path=self.root/w.INSPECTION_REPORT;v=strict_json(path.read_bytes());v['fixed_cameras']['room_NE']['matrix_world'][0][3]+=.1;path.write_bytes(encoded(v))
        with self.assertRaises(ValueError):w.verify_inspection(self.root,self.f.cp,self.f.clip)
    def test_missing_native_readback_coverage_rejected(self):
        path=self.root/w.INSPECTION_REPORT;v=strict_json(path.read_bytes());v['geometry_audit']['shoe_vertices_checked']-=172;path.write_bytes(encoded(v))
        with self.assertRaises(ValueError):w.verify_inspection(self.root,self.f.cp,self.f.clip)
    def test_existing_return_archive_not_overwritten(self):
        path=self.root/w.RETURN;publish(path,b'keep old archive')
        with self.assertRaises(FileExistsError):self.make()
        self.assertEqual(path.read_bytes(),b'keep old archive')

if __name__=='__main__':
    print('Constructed native witnesses and blank PNGs; NOT Blender render evidence.',flush=True)
    unittest.main(argv=[sys.argv[0]]+fixture.remaining,verbosity=2)
