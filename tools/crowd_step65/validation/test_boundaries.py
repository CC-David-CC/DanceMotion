"""Independent small standard-library boundary checks; no native claims."""
from __future__ import annotations
import errno
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'step65_package'))
import dm65_io as io


class FileBoundaries(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        (self.root/'data').mkdir()

    def test_strict_json_rejects_duplicate_keys_and_infinite_exponents(self):
        for raw in (b'{"x":1,"x":2}',b'{"x":NaN}',b'{"x":1e1000}'):
            with self.subTest(raw=raw),self.assertRaises(ValueError):io.strict_json(raw)

    def test_relative_and_symlink_escapes_are_refused(self):
        outside=self.root/'outside';outside.write_bytes(b'retained')
        (self.root/'data/alias').symlink_to(outside)
        (self.root/'data/dir_alias').symlink_to(self.root,target_is_directory=True)
        for rel in ('../outside','/outside','data/../outside','data//alias','data/./alias','data\\alias','data/alias','data/dir_alias/outside'):
            with self.subTest(rel=rel),self.assertRaises(ValueError):io.safe(self.root,rel)
        self.assertEqual(outside.read_bytes(),b'retained')

    def test_publish_refuses_overwrite_and_preserves_existing_bytes(self):
        target=self.root/'data/answer.json';io.publish(target,{'value':1})
        before=target.read_bytes()
        with self.assertRaises(FileExistsError):io.publish(target,{'value':2})
        self.assertEqual(target.read_bytes(),before)

    def test_changed_input_refused_even_with_same_length(self):
        p=self.root/'data/input';p.write_bytes(b'abc')
        pin={'data/input':io.sha(p)};p.write_bytes(b'abd')
        with self.assertRaisesRegex(ValueError,'Input changed'):io.recheck(self.root,pin)

    def test_return_has_exact_hash_inventory_and_never_overwrites(self):
        p=self.root/'data/evidence.json';io.publish(p,{'status':'constructed_test'})
        archive=io.create_return(self.root,'data/return.zip',['data/evidence.json'],prior_files={'old/input':'a'*64},scope='constructed boundary test')
        before=archive.read_bytes()
        with ZipFile(archive) as z:
            self.assertEqual(set(z.namelist()),{'data/evidence.json','return_manifest.json'})
            manifest=json.loads(z.read('return_manifest.json'))
            self.assertEqual(manifest['files'],{'data/evidence.json':hashlib.sha256(z.read('data/evidence.json')).hexdigest()})
        with self.assertRaises(FileExistsError):io.create_return(self.root,'data/return.zip',['data/evidence.json'],prior_files={},scope='cannot overwrite')
        self.assertEqual(archive.read_bytes(),before)

    def test_changed_payload_during_packaging_cannot_be_accepted(self):
        target=self.root/'data/evidence';target.write_bytes(b'first')
        original=ZipFile.write
        def changed(archive,filename,arcname=None,*args,**kwargs):
            Path(filename).write_bytes(b'after')
            return original(archive,filename,arcname,*args,**kwargs)
        with patch.object(ZipFile,'write',changed),self.assertRaisesRegex(ValueError,'Return file differs'):
            io.create_return(self.root,'data/partial.zip',['data/evidence'],prior_files={},scope='constructed mutation test')

    def test_failed_command_retains_exact_log(self):
        log=self.root/'data/child.log'
        with self.assertRaisesRegex(ValueError,'Command exited with code 7'):
            io.execute(self.root,[sys.executable,'-c','print("constructed failure"); raise SystemExit(7)'],log)
        self.assertEqual(log.read_bytes(),b'constructed failure\n')

    @unittest.skipUnless(os.name=='posix','Linux target process-group behavior')
    def test_cancelled_owned_child_stops_before_execute_returns(self):
        log=self.root/'data/cancel.log';pid=[]
        def interrupt_on_child(message,*args,**kwargs):
            if str(message).startswith('CHILD_PID='):
                pid.append(int(str(message).split('=',1)[1]));raise KeyboardInterrupt()
        with patch.object(io,'print',interrupt_on_child,create=True),self.assertRaises(KeyboardInterrupt):
            io.execute(self.root,[sys.executable,'-u','-c','import os,time;print("CHILD_PID="+str(os.getpid()),flush=True);time.sleep(60)'],log)
        self.assertEqual(len(pid),1)
        with self.assertRaises(ProcessLookupError):os.kill(pid[0],0)
        self.assertIn(('CHILD_PID='+str(pid[0])).encode(),log.read_bytes())


if __name__=='__main__':unittest.main(verbosity=2)
