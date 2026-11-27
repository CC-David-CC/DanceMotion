#!/usr/bin/env python3
"""Constructed installer/return-packet tests. No simulation or native engine."""
from __future__ import annotations
import copy, gzip, json, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile
sys.dont_write_bytecode=True
import whole_checkpoint as cp
import install
import whole_study as study

class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);(self.root/'data').mkdir()
        self.migration,self.payload=install.payloads();self.original={}
        for rel,item in self.migration['files'].items():
            raw=(cp.HERE/'fixtures'/(Path(rel).stem+'_before.py')).read_bytes()
            self.assertEqual(cp.digest(raw),item['before'])
            p=self.root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw);self.original[rel]=raw
        self.checkpoint=SimpleNamespace(snapshot={str(self.root/r):v for r,v in self.original.items()})
    def test_exact_backups_and_payloads(self):
        backup=install.transition(self.root,self.checkpoint)
        for rel,raw in self.original.items():
            self.assertEqual((backup/rel).read_bytes(),raw)
            self.assertEqual((self.root/rel).read_bytes(),self.payload[rel])
        self.assertEqual(cp.strict((self.root/cp.RECEIPT).read_bytes())['migration'],self.migration)
    def test_existing_transition_not_rewritten(self):
        install.transition(self.root,self.checkpoint)
        before={p.relative_to(self.root):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with self.assertRaisesRegex(ValueError,'already present'):install.transition(self.root,self.checkpoint)
        self.assertEqual(before,{p.relative_to(self.root):p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
    def test_mixed_migration_rejected(self):
        rel=next(iter(self.payload));(self.root/rel).write_bytes(self.payload[rel])
        with self.assertRaisesRegex(ValueError,'Partial'):install.current(self.root)
    def test_unrecognized_edit_preserved(self):
        rel=next(iter(self.payload));(self.root/rel).write_bytes(b'# operator edit\n')
        with self.assertRaisesRegex(ValueError,'Changed source'):install.current(self.root)
        self.assertEqual((self.root/rel).read_bytes(),b'# operator edit\n')
    def test_receipt_conflict_stops_before_backup(self):
        p=self.root/cp.RECEIPT;p.write_text('existing')
        with self.assertRaisesRegex(ValueError,'receipt already'):install.transition(self.root,self.checkpoint)
        self.assertEqual(p.read_text(),'existing');self.assertFalse((self.root/'data/source_backups').exists())
    def test_changed_checkpoint_stops(self):
        extra=self.root/'data/earlier';extra.write_bytes(b'changed');self.checkpoint.snapshot[str(extra)]=b'old'
        with self.assertRaisesRegex(ValueError,'Input changed'):install.transition(self.root,self.checkpoint)
        self.assertFalse((self.root/'data/source_backups').exists())
    def test_source_symlink_refused(self):
        rel=next(iter(self.payload));p=self.root/rel;p.unlink();p.symlink_to(self.root/'data/missing')
        with self.assertRaisesRegex(ValueError,'[Ss]ymlink'):install.current(self.root)
    def test_create_only_publication(self):
        p=self.root/'data/file';install.publish(p,b'first')
        with self.assertRaises(FileExistsError):install.publish(p,b'second')
        self.assertEqual(p.read_bytes(),b'first')
    def test_failure_rolls_back_own_changes(self):
        actual=install.publish;calls=0
        def failing(path,raw,replace=False):
            nonlocal calls
            if replace:
                calls+=1
                if calls==2:raise OSError('injected replacement failure')
            return actual(path,raw,replace)
        with patch.object(install,'publish',side_effect=failing):
            with self.assertRaisesRegex(OSError,'injected'):install.transition(self.root,self.checkpoint)
        for rel,raw in self.original.items():self.assertEqual((self.root/rel).read_bytes(),raw)
        self.assertFalse((self.root/cp.RECEIPT).exists())
    def test_rollback_preserves_concurrent_operator_edit(self):
        actual=install.publish;committed=[]
        def failing(path,raw,replace=False):
            if replace:
                if committed:
                    committed[0].write_bytes(b'# concurrent operator edit\n')
                    raise OSError('injected later publication failure')
                committed.append(path)
            return actual(path,raw,replace)
        with patch.object(install,'publish',side_effect=failing):
            with self.assertRaises(OSError):install.transition(self.root,self.checkpoint)
        self.assertEqual(committed[0].read_bytes(),b'# concurrent operator edit\n')
        self.assertFalse((self.root/cp.RECEIPT).exists())
    def test_payload_manifest_mismatch_rejected(self):
        bad=copy.deepcopy(self.migration);bad['files'][next(iter(self.payload))]['after']='0'*64
        actual=install.strict
        with patch.object(install,'strict',return_value=bad):
            with self.assertRaisesRegex(ValueError,'Payload hash'):install.payloads()
    def test_scope_cannot_add_another_source(self):
        bad=copy.deepcopy(self.migration);bad['files']['src/unrelated.py']={}
        with patch.object(install,'strict',return_value=bad):
            with self.assertRaisesRegex(ValueError,'Unexpected'):install.payloads()

class PacketTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.out=self.root/'out';self.out.mkdir();self.bundle=self.root/'return.zip'
        for name in ('report.json','plan.json','actuation_report.json','controller_native_probe.json',
                     'relative_orientation_probe.json','target_geometry.json','captured_optimizer_regression.json'):
            (self.out/name).write_text('{"constructed_fixture":true}\n')
        self.trials=[]
        for rate,steps in ((1000,30),(2000,60)):
            label='constructed_'+str(rate);dt=1/rate;count=steps+1
            row={'label':label,'timestep_s':dt,'integration_steps':steps,'trace_samples':count,'canonical_samples':4}
            raw=gzip.compress(b'{}\n'*4,mtime=0);name=label+'_canonical.jsonl.gz';(self.out/name).write_bytes(raw)
            row.update(canonical_file=name,canonical_sha256=cp.digest(raw))
            for kind in ('diagnostic_trace','controller_trace'):
                # Preserve deliberate floating-point offsets, never replace clock values.
                lines=[json.dumps({'integration_index':i,'time_seconds':i*dt+1e-15,'marker':kind}).encode() for i in range(count)]
                raw=gzip.compress(b'\n'.join(lines)+b'\n',mtime=0);name=label+'_'+kind+'.jsonl.gz';(self.out/name).write_bytes(raw)
                row[kind]={'file':name,'sha256':cp.digest(raw),'states':count}
            self.trials.append(row)
    def test_explicit_subset_and_original_timestamps(self):
        result=study.review_packet(self.out,self.bundle,self.trials)
        with ZipFile(self.bundle) as archive:
            for trial in self.trials:
                for key in ('diagnostic_trace','controller_trace'):
                    entry=trial[key];name=entry['file'].removesuffix('.jsonl.gz')+'_review_100hz.jsonl.gz'
                    source=gzip.decompress((self.out/entry['file']).read_bytes()).splitlines()
                    selected=gzip.decompress(archive.read(name)).splitlines();stride=round(.01/trial['timestep_s'])
                    self.assertEqual(selected,source[::stride]);self.assertEqual(len(selected),4)
                    self.assertEqual(result['files'][name]['source_samples'],trial['trace_samples'])
                    self.assertEqual(result['files'][name]['representation'],'sampled_native_rows')
    def test_complete_canonical_recording_preserved(self):
        study.review_packet(self.out,self.bundle,self.trials)
        with ZipFile(self.bundle) as archive:
            for trial in self.trials:self.assertEqual(archive.read(trial['canonical_file']),(self.out/trial['canonical_file']).read_bytes())
    def test_source_files_unchanged(self):
        before={p.name:p.read_bytes() for p in self.out.iterdir()}
        study.review_packet(self.out,self.bundle,self.trials)
        self.assertTrue(all((self.out/name).read_bytes()==raw for name,raw in before.items()))
    def test_every_archive_content_hash_matches(self):
        result=study.review_packet(self.out,self.bundle,self.trials)
        with ZipFile(self.bundle) as archive:
            self.assertEqual(set(archive.namelist()),set(result['files'])|{'review_manifest.json'})
            for name,item in result['files'].items():self.assertEqual(cp.digest(archive.read(name)),item['sha256'])
    def test_existing_bundle_preserved(self):
        self.bundle.write_bytes(b'previous')
        with self.assertRaises(FileExistsError):study.review_packet(self.out,self.bundle,self.trials)
        self.assertEqual(self.bundle.read_bytes(),b'previous')
    def test_changed_canonical_rejected(self):
        (self.out/self.trials[0]['canonical_file']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Canonical output changed'):study.review_packet(self.out,self.bundle,self.trials)
    def test_changed_telemetry_rejected(self):
        (self.out/self.trials[0]['diagnostic_trace']['file']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Telemetry changed'):study.review_packet(self.out,self.bundle,self.trials)
    def rewrite(self,modifier):
        t=self.trials[0];e=t['diagnostic_trace'];p=self.out/e['file'];rows=[cp.strict(x) for x in gzip.decompress(p.read_bytes()).splitlines()]
        modifier(rows);raw=gzip.compress(b'\n'.join(json.dumps(r).encode() for r in rows)+b'\n',mtime=0);p.write_bytes(raw);e['sha256']=cp.digest(raw)
    def test_missing_native_row_rejected(self):
        self.rewrite(lambda rows:rows.pop())
        with self.assertRaisesRegex(ValueError,'coverage'):study.review_packet(self.out,self.bundle,self.trials)
    def test_reordered_native_row_rejected(self):
        self.rewrite(lambda rows:rows.reverse())
        with self.assertRaisesRegex(ValueError,'clock'):study.review_packet(self.out,self.bundle,self.trials)
    def test_nonfinite_native_row_rejected(self):
        self.rewrite(lambda rows:rows[1].update(time_seconds=float('nan')))
        with self.assertRaises(ValueError):study.review_packet(self.out,self.bundle,self.trials)
    def test_missing_required_report_rejected(self):
        (self.out/'target_geometry.json').unlink()
        with self.assertRaises(FileNotFoundError):study.review_packet(self.out,self.bundle,self.trials)
    def test_sampling_stride_must_be_exact(self):
        self.trials[0]['timestep_s']=.003
        with self.assertRaisesRegex(ValueError,'exact native subset'):study.review_packet(self.out,self.bundle,self.trials)

if __name__=='__main__':
    print('Constructed source-publication and sampled return-file tests; no native physics.',flush=True)
    unittest.main(verbosity=2)
