"""Actual checkpoint + constructed missing-frame evidence; NOT new Blender results."""
from __future__ import annotations
import argparse, ast, copy, json, shutil, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from dm58_common import *
from dm58_index import joined_catalog,check_catalog
from dm58_verify import verify_batch
from dm58_review import render_page
from test_fixture import copy_inputs,prepare

p=argparse.ArgumentParser(add_help=False);p.add_argument('--project',default='.');args,rest=p.parse_known_args()
ROOT=Path(args.project).resolve();modules=bind(ROOT);c=modules['capture_core'];s=modules['capture_schedule']

class ScheduleTests(unittest.TestCase):
    def request(self):return work_request(ROOT)
    def rejected(self,fn):
        value=self.request();fn(value)
        with self.assertRaises((ValueError,TypeError,KeyError)):s.validate_request(value)
    def test_exact_missing_partition(self):
        self.assertEqual(len(MISSING_FRAMES),22);self.assertFalse(set(MISSING_FRAMES)&set(REUSED_FRAMES));self.assertEqual(sorted((*MISSING_FRAMES,*REUSED_FRAMES)),list(FRAMES))
    def test_sparse_work_is_not_video(self):self.assertIsNone(s.validate_request(self.request())['presentation_fps'])
    def test_preserves_source_hash(self):self.assertEqual(self.request()['source_sha256'],read(ROOT,BASE)['input_sha256']['data/physics_step52.json'])
    def test_duplicate_frame_rejected(self):self.rejected(lambda r:r['source_frames'].insert(1,r['source_frames'][0]))
    def test_reversed_frame_rejected(self):self.rejected(lambda r:r['source_frames'].reverse())
    def test_boolean_frame_rejected(self):self.rejected(lambda r:r['source_frames'].__setitem__(0,True))
    def test_empty_frame_rejected(self):self.rejected(lambda r:r.update(source_frames=[]))
    def test_oversized_frame_work_rejected(self):self.rejected(lambda r:r.update(source_frames=list(range(1,102))))
    def test_duplicate_camera_rejected(self):self.rejected(lambda r:r['camera_order'].append(CAMERA))
    def test_empty_camera_rejected(self):self.rejected(lambda r:r.update(camera_order=[]))
    def test_wrong_rate_not_masked(self):self.rejected(lambda r:r.update(presentation_fps=25))
    def test_boolean_rate_rejected(self):self.rejected(lambda r:r.update(presentation_fps=True))
    def test_noninteger_source_fps_rejected(self):self.rejected(lambda r:r.update(source_fps=100.0))
    def test_unknown_schema_rejected(self):self.rejected(lambda r:r.update(schema='anything'))
    def test_unknown_fields_rejected(self):self.rejected(lambda r:r.update(ignore_camera_change=True))
    def test_bad_hash_rejected(self):self.rejected(lambda r:r.update(source_sha256='x'))
    def test_legacy_schedule_unchanged(self):
        r=self.request();r.update(schema=s.REQUEST_SCHEMA,source_frames=list(FRAMES),camera_order=list(s.CAMERAS),presentation_fps=25)
        self.assertEqual(s.validate_request(r),r)
        r['camera_order']=[CAMERA]
        with self.assertRaises(ValueError):s.validate_request(r)
    def test_three_frame_cli_unchanged(self):
        self.assertEqual(c.parse_frames('701,749,797'),REUSED_FRAMES)
        with self.assertRaises(ValueError):c.parse_frames('701,705')
    def test_validation_owns_values(self):
        r=self.request();out=s.validate_request(r);r['source_frames'][0]=1;self.assertNotEqual(out,r)

class CaptureAndComposition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='dm58-constructed-');cls.root=Path(cls.temp.name)
        copy_inputs(ROOT,cls.root);cls.b,cls.m=prepare(cls.root,modules)
        cls.catalog=joined_catalog(cls.root,modules);cls.counts,cls.trace=check_catalog(cls.root,cls.catalog,modules)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def corrupt(self,fn):
        m=copy.deepcopy(self.m);fn(m)
        with self.assertRaises((ValueError,KeyError,TypeError)):c.verify_annotations(self.root,m,self.b)
    def test_complete_constructed_batch(self):
        out=verify_batch(self.root,modules,self.b);self.assertEqual((out['images'],out['image_joint_projection_checks']),(22,1408))
    def test_actual_bind_inputs_accepts_sparse_work_request(self):
        report_path=safe(self.root,INSPECTION);old_report=report_path.read_bytes();request_path=safe(self.root,REQUEST);old_request=request_path.read_bytes()
        report=strict(old_report);fake=safe(self.root,report['blend_file'],False);fake.parent.mkdir(parents=True,exist_ok=True);fake.write_bytes(b'CONSTRUCTED native file placeholder; not Blender')
        report['blend_sha256']=sha(fake);report_path.write_bytes(encoded(report))
        request=strict(old_request);request['inspection_report_sha256']=sha(report_path);request_path.write_bytes(encoded(request))
        try:
            bound=c.bind_inputs(self.root,INSPECTION,schedule_file=SCHEDULE,camera_request_file=REQUEST)
            self.assertEqual([f['frame'] for f in bound['selected']],list(MISSING_FRAMES));self.assertEqual(bound['capture_schedule']['image_count'],22)
            with self.assertRaises(ValueError):c.bind_inputs(self.root,INSPECTION,schedule_file=SCHEDULE)
            wrong=read(self.root,SCHEDULE);wrong['camera_order']=['undeclared'];old_work=safe(self.root,SCHEDULE).read_bytes();safe(self.root,SCHEDULE).write_bytes(encoded(wrong))
            try:
                with self.assertRaises(ValueError):c.bind_inputs(self.root,INSPECTION,schedule_file=SCHEDULE,camera_request_file=REQUEST)
            finally:safe(self.root,SCHEDULE).write_bytes(old_work)
        finally:
            report_path.write_bytes(old_report);request_path.write_bytes(old_request);fake.unlink()
    def test_missing_frame_rejected(self):self.corrupt(lambda m:m['frames'].pop())
    def test_missing_image_rejected(self):self.corrupt(lambda m:m['images'].pop())
    def test_reordered_images_rejected(self):self.corrupt(lambda m:m['images'].reverse())
    def test_duplicate_image_rejected(self):self.corrupt(lambda m:m['images'].__setitem__(1,copy.deepcopy(m['images'][0])))
    def test_reused_frame_cannot_be_new(self):self.corrupt(lambda m:m['selected_source_frames'].__setitem__(0,701))
    def test_wrong_timestamp_rejected(self):self.corrupt(lambda m:m['frames'][0].update(time_seconds=7.04))
    def test_wrong_identity_rejected(self):self.corrupt(lambda m:m['frames'][0]['people'][0].update(id='dancer_002'))
    def test_wrong_joint_label_rejected(self):self.corrupt(lambda m:m['images'][0]['people'][0]['joints']['pelvis']['pixel_xy'].__setitem__(0,0))
    def test_wrong_camera_sample_rejected(self):self.corrupt(lambda m:m['camera_samples'][str(MISSING_FRAMES[0])][CAMERA]['native_signature']['matrix_world'][0].__setitem__(3,0))
    def test_pose_floor_fix_rejected(self):self.corrupt(lambda m:m['frames'][0]['people'][0]['canonical_state']['root_position'].__setitem__(2,1))
    def test_original_geometry_change_rejected(self):self.corrupt(lambda m:m['images'][0]['native_witness']['original_snapshot_after'].update(sha256='0'*64))
    def test_exposure_change_rejected(self):
        rel='data/'+CAPTURE+'/annotations.json';old=safe(self.root,rel).read_bytes();m=copy.deepcopy(self.m);m['render_settings']['color_management']['exposure']=1
        safe(self.root,rel).write_bytes(encoded(m))
        try:
            with self.assertRaises(ValueError):verify_batch(self.root,modules,self.b)
        finally:safe(self.root,rel).write_bytes(old)
    def test_png_corruption_rejected(self):
        path=safe(self.root,self.m['images'][0]['path']);old=path.read_bytes();path.write_bytes(old[:-3])
        try:
            with self.assertRaises(ValueError):c.verify_annotations(self.root,self.m,self.b)
        finally:path.write_bytes(old)
    def test_full_five_by_twentyfive_grid(self):self.assertEqual((self.counts['images'],self.counts['streams'],self.counts['world_samples']),(125,5,25))
    def test_all_subsets_and_permutations(self):self.assertEqual((self.counts['subsets'],self.counts['order_permutations']),(775,8125))
    def test_original_observations_preserved(self):
        for folder in ['data/observations_step56','data/camera_step57']:
            for row in read(self.root,folder+'/observations.json')['items']:self.assertEqual(self.catalog.by_id[row['id']],row)
    def test_one_mobile_stream_not_twentyfive(self):
        ids={r['stream_id'] for oid,r in self.catalog.by_id.items() if self.catalog.supervised(oid)['view']['source_camera_id']==CAMERA};self.assertEqual(len(ids),1)
    def test_world_targets_exactly_shared(self):self.assertEqual(self.catalog.supervision['world_samples'],read(self.root,'data/observations_step56/supervision.json')['world_samples'])
    def test_no_motion_reconstruction_in_index(self):
        source=(HERE/'dm58_index.py').read_text();self.assertNotIn('forward_kinematics(',source);self.assertNotIn('bpy',source)
    def test_calibration_ref_changes_per_observation(self):
        refs=[v['camera_sample_ref']['pointer'] for v in self.catalog.supervision['views'].values() if v['source_camera_id']==CAMERA];self.assertEqual(len(set(refs)),25)
    def test_same_camera_request_file_reused(self):self.assertEqual(self.m['camera_request_file'],REQUEST)
    def test_no_surface_measurement_invented(self):
        for v in self.catalog.supervision['views'].values():self.assertEqual((v['surface_measurement_status'],v['surface_queries_ref'],v['surface_query_indices']),('not_measured',None,[]))
    def test_real_reader_input_has_no_truth(self):
        io=modules['dm55_io'];store=io.Store(self.root,self.catalog.assets)
        for r in self.catalog.inputs(store,self.catalog.by_id):self.assertEqual(set(r.__dataclass_fields__),{'observation_token','stream_token','timestamp_s','width','height','png_bytes'})
    def test_shared_reader_causal_histories(self):
        self.assertEqual(len(self.trace['scenarios']),3)
        for scenario in self.trace['scenarios']:
            for i,p in enumerate(scenario['packets']):
                for h in p['histories']:
                    self.assertEqual(len(h['observation_ids']),min(8,i+1));self.assertEqual(h['newest_age_s'],0)
    def test_tampered_surface_status_cannot_pass(self):
        t=copy.deepcopy(self.catalog.supervision);next(iter(t['views'].values()))['surface_measurement_status']='visible'
        cat=modules['dm55_catalog'].Catalog(self.catalog.observations,t,self.catalog.assets)
        with self.assertRaises(ValueError):check_catalog(self.root,cat,modules)
    def test_review_is_reference_only_and_unmarked_images(self):
        raw=render_page(self.catalog,self.root,modules,self.trace).decode();self.assertIn('PRIVILEGED_DIAGNOSTIC_NOT_MODEL_INPUT',raw)
        self.assertIn('../capture_step57_smoke/',raw);self.assertIn('capture_step58_missing/',raw);self.assertIn('first-surface',raw.lower())
    def test_review_all_25_frames_and_five_views(self):
        raw=render_page(self.catalog,self.root,modules,self.trace).decode();d=strict(raw.split('<script id="DATA" type="application/json">')[1].split('</script>')[0]);self.assertEqual(len(d['images']),125);self.assertEqual(len(d['trace']['scenarios'][0]['packets']),25)
    def test_roundtrip_catalog(self):
        cls=modules['dm55_catalog'].Catalog;c2=cls(strict(encoded(self.catalog.observations)),strict(encoded(self.catalog.supervision)),strict(encoded(self.catalog.assets)))
        self.assertEqual(c2.by_id,self.catalog.by_id)
    def test_late_tick_keeps_same_world(self):
        packet=self.trace['scenarios'][0]['packets'][-1];w=self.catalog.supervised(packet['new_observation_ids'][0])['world_sample'];self.assertEqual(w['source_frame'],797)
    def test_final_presentation_is_one_second_not_point96(self):self.assertEqual(plan(self.root)['presentation_duration_seconds'],1.)

class FileTests(unittest.TestCase):
    def test_package_manifest(self):package_check()
    def test_source_checkpoint_unchanged(self):checkpoint(ROOT)
    def test_two_declared_replacements_only(self):self.assertEqual(set(read(HERE,'migration.json')['files']),{'tools/capture_step40/capture_core.py','tools/capture_step40/capture_schedule.py'})
    def test_payload_hashes(self):
        for v in read(HERE,'migration.json')['files'].values():self.assertEqual(sha(safe(HERE,v['payload'])),v['after'])
    def test_no_second_native_render_call(self):
        for name in ['dm58_workflow.py','dm58_index.py','dm58_review.py','dm58_verify.py']:
            self.assertNotIn('bpy.ops',safe(HERE,name).read_text())
    def test_capture_math_and_limits_not_relaxed(self):self.assertEqual((c.GEOMETRY_TOLERANCE_M,c.PROJECTION_TOLERANCE_PX,c.KINEMATIC_TOLERANCE_M,c.DERIVED_PIXEL_TOLERANCE_PX),(1e-6,.002,1e-10,1e-8))
    def test_strict_json(self):
        for raw in ['{"x":1,"x":2}','{"x":NaN}','{"x":1e999}']:
            with self.assertRaises(ValueError):strict(raw)
    def test_paths(self):
        for rel in ['../x','/tmp/x','data/./a','data//a','data\\a']:
            with self.assertRaises(ValueError):safe(ROOT,rel,False)
    def test_create_only(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'a';publish(p,b'old')
            with self.assertRaises(FileExistsError):publish(p,b'new')
            self.assertEqual(p.read_bytes(),b'old')
    def test_guard_preserves_occupied(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/WORK).mkdir(parents=True);publish(root/WORK/'keep',b'keep')
            with self.assertRaises(ValueError):guard(root)
            self.assertEqual((root/WORK/'keep').read_bytes(),b'keep')
    def test_symlink_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'data').symlink_to('/tmp')
            with self.assertRaises(ValueError):guard(root)
    def test_no_native_or_model_import(self):
        self.assertFalse({'bpy','mujoco','torch','tensorflow'}&set(sys.modules))
    def test_compile_all_python(self):
        for p in HERE.rglob('*.py'):compile(p.read_text(),str(p),'exec')

if __name__=='__main__':
    print('Actual accepted files plus CONSTRUCTED missing-frame RGB/native witnesses. Not native Step58 rendering.',flush=True)
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]);result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)
    print('STEP58_CONTRACT_TESTS_PASS tests='+str(result.testsRun),flush=True)
