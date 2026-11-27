"""Sequence contracts using REAL recorded states but CONSTRUCTED image/native witnesses."""
from __future__ import annotations
import argparse
import ast
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
from zipfile import ZipFile

p=argparse.ArgumentParser(add_help=False);p.add_argument('--project',default='.');p.add_argument('--runtime',default=None)
args,_=p.parse_known_args();PROJECT=Path(args.project).resolve()
RUNTIME=Path(args.runtime).resolve() if args.runtime else PROJECT/'tools/capture_step40'
sys.path.insert(0,str(RUNTIME));sys.path.insert(0,str(PROJECT/'src'))
import capture_core as core
import capture_schedule as schedule
spec=importlib.util.spec_from_file_location('inherited_fixture',RUNTIME/'test_capture.py')
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
FRAMES=list(range(301,401,4))


def request(source_hash):
    return {'schema':schedule.REQUEST_SCHEMA,'source_manifest':'data/physics_step39.json',
            'source_sha256':source_hash,'source_fps':100,'source_frames':FRAMES[:],
            'presentation_fps':25,'camera_order':list(core.CAMERAS)}


class ScheduleTests(unittest.TestCase):
    def samples(self):
        return [{'frame':f,'time_seconds':(f-1)/100-2e-13} for f in FRAMES]
    def test_exact_25_and_excluded_endpoint(self):
        self.assertEqual((len(FRAMES),FRAMES[0],FRAMES[-1]),(25,301,397));self.assertNotIn(401,FRAMES)
    def test_separate_source_and_presentation_clock(self):
        s=schedule.build_schedule(self.samples(),100,25)
        self.assertEqual(s['presentation_duration_seconds'],1.0)
        self.assertEqual(s['nominal_sample_span_seconds'],.96)
        self.assertEqual([r['presentation_time_seconds'] for r in s['samples']],[i/25 for i in range(25)])
        self.assertEqual(s['samples'][0]['source_time_seconds'],3-2e-13)
    def test_sparse_selection_has_no_invented_frame_rate(self):
        s=schedule.build_schedule([{'frame':1,'time_seconds':0.},{'frame':11,'time_seconds':.1}],100)
        self.assertIsNone(s['presentation_fps']);self.assertIsNone(s['presentation_duration_seconds'])
    def test_duplicate_reversed_zero_bool_and_over_budget_rejected(self):
        for f in [[1,1],[2,1],[0],[True],list(range(1,102))]:
            with self.assertRaises(ValueError):schedule.validate_selection(f)
    def test_nonaligned_rate_rejected(self):
        for rate in [30,24,0,101,True,25.0,float('nan')]:
            with self.assertRaises(ValueError):schedule.build_schedule(self.samples(),100,rate)
    def test_irregular_stride_rejected(self):
        samples=self.samples();samples[4]['frame']+=1
        with self.assertRaises(ValueError):schedule.build_schedule(samples,100,25)
    def test_clock_drift_rejected(self):
        samples=self.samples();samples[4]['time_seconds']+=.0001
        with self.assertRaises(ValueError):schedule.build_schedule(samples,100,25)
    def test_request_extra_fields_rejected(self):
        v=request('a'*64);v['interpolate']=True
        with self.assertRaises(ValueError):schedule.validate_request(v)
    def test_request_all_cameras_required(self):
        for cameras in [list(core.CAMERAS)[:-1],list(reversed(core.CAMERAS)),['inspection_camera']*4]:
            v=request('a'*64);v['camera_order']=cameras
            with self.assertRaises(ValueError):schedule.validate_request(v)
    def test_request_does_not_alias_or_mutate(self):
        v=request('a'*64);out=schedule.validate_request(v);out['source_frames'][0]=1
        self.assertEqual(v['source_frames'],FRAMES)
    def test_late_window_uses_same_schedule_model(self):
        samples=[{'frame':f,'time_seconds':(f-1)/100} for f in range(501,601,4)]
        s=schedule.build_schedule(samples,100,25);self.assertEqual(s['samples'][0]['source_frame'],501)


class SequenceFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Fixture.setUpClass();cls.root=fixture.Fixture.root
        cls.request_path='tools/capture_step41/schedule.json'
        (cls.root/'tools/capture_step41').mkdir(parents=True)
        cls.req=request(core.sha_file(cls.root/'data/physics_step39.json'))
        core.publish(cls.root/cls.request_path,cls.req)
        cls.bundle=core.bind_inputs(cls.root,fixture.Fixture.report_rel,schedule_file=cls.request_path)
        m=core.dataset_header(cls.bundle,'sequence_fixture');cls.manifest=m
        base=fixture.Fixture.manifest
        m['render_settings']=copy.deepcopy(base['render_settings'])
        m['native_checks']=copy.deepcopy(base['native_checks'])
        m['native_checks']['room']['perspective_projection_checks']=3200
        audit=base['native_checks']['frame_geometry'][0]['geometry']
        m['native_checks']['frame_geometry']=[{'source_frame':f,'geometry':copy.deepcopy(audit)} for f in FRAMES]
        (cls.root/'renders/sequence_fixture').mkdir(parents=True)
        (cls.root/'data/sequence_fixture').mkdir(parents=True)
        raw=fixture.png_bytes()
        for frame in m['frames']:
            for cam in core.CAMERAS:
                rel=core.image_relative('sequence_fixture',cam,frame['source_frame']);(cls.root/rel).write_bytes(raw)
                people=core.expected_image_people(frame,m['cameras'][cam])
                h=core.sha_bytes(str(frame['source_frame']).encode())
                m['images'].append({'source_frame':frame['source_frame'],'time_seconds':frame['time_seconds'],
                    'camera_id':cam,'path':rel,'file':core.png_info(cls.root/rel,(1280,720)),'people':people,
                    'native_witness':{'active_camera':cam,'source_frame':frame['source_frame'],'frame_subframe':0.,
                    'camera_signature':m['cameras'][cam]['native_signature'],'scene_snapshot_before':h,
                    'scene_snapshot_after':h,'projected_joint_pixels':{person['id']:{n:j['pixel_xy'] for n,j in person['joints'].items()} for person in people}}})
        preview=core.preview_html(m);(cls.root/'renders/sequence_fixture/index.html').write_bytes(preview)
        m['preview']={'path':'renders/sequence_fixture/index.html','sha256':core.sha_bytes(preview)}
    @classmethod
    def tearDownClass(cls):fixture.Fixture.tearDownClass()
    def rejected(self,mutate):
        m=copy.deepcopy(self.manifest);mutate(m)
        with self.assertRaises((ValueError,KeyError,TypeError)):core.verify_annotations(self.root,m,self.bundle)
    def test_complete_sequence_contract(self):
        r=core.verify_annotations(self.root,self.manifest,self.bundle)
        self.assertEqual(r['status'],'FIXED_CAMERA_SEQUENCE_VERIFIED');self.assertEqual(r['images'],100)
        self.assertEqual(r['unique_3d_joint_positions'],800);self.assertEqual(r['image_joint_projection_checks'],3200)
        self.assertFalse(r['full_sequence_rendered']);self.assertTrue(r['complete_schedule_rendered'])
    def test_original_states_preserved_at_all_25_instants(self):
        for a,b in zip(self.manifest['frames'],self.bundle['selected']):
            self.assertEqual(a['time_seconds'],b['time_seconds']);self.assertEqual(a['people'][0]['canonical_state'],b['people'][0])
    def test_missing_last_image_rejected(self):self.rejected(lambda m:m['images'].pop())
    def test_duplicate_last_image_rejected(self):self.rejected(lambda m:m['images'].__setitem__(-1,m['images'][-2]))
    def test_camera_order_swap_rejected(self):self.rejected(lambda m:m['images'].__setitem__(slice(0,2),[m['images'][1],m['images'][0]]))
    def test_time_order_swap_rejected(self):self.rejected(lambda m:m['images'].__setitem__(slice(0,8),m['images'][4:8]+m['images'][:4]))
    def test_camera_one_tick_ahead_rejected(self):self.rejected(lambda m:m['images'][1].update(source_frame=305))
    def test_timestamp_rounded_rejected(self):self.rejected(lambda m:m['images'][0].update(time_seconds=3.))
    def test_renumbered_source_frame_rejected(self):self.rejected(lambda m:m['frames'][0].update(source_frame=1))
    def test_changed_capture_index_rejected(self):self.rejected(lambda m:m['capture_schedule']['samples'][1].update(capture_index=2))
    def test_boolean_index_rejected(self):self.rejected(lambda m:m['capture_schedule']['samples'][1].update(capture_index=True))
    def test_float_rate_rejected(self):self.rejected(lambda m:m['capture_schedule'].update(presentation_fps=25.0))
    def test_changed_presentation_rate_rejected(self):self.rejected(lambda m:m['capture_schedule'].update(presentation_fps=24))
    def test_wrong_duration_rejected(self):self.rejected(lambda m:m['capture_schedule'].update(presentation_duration_seconds=.96))
    def test_clock_substitution_rejected(self):self.rejected(lambda m:m['capture_schedule']['samples'][0].update(source_time_seconds=0.))
    def test_changed_scene_between_cameras_rejected(self):
        def change(m):m['images'][1]['native_witness'].update(scene_snapshot_before='f'*64,scene_snapshot_after='f'*64)
        self.rejected(change)
    def test_missing_sample_geometry_rejected(self):self.rejected(lambda m:m['native_checks']['frame_geometry'].pop())
    def test_bad_room_projection_count_rejected(self):self.rejected(lambda m:m['native_checks']['room'].update(perspective_projection_checks=384))
    def test_large_body_audit_error_rejected(self):self.rejected(lambda m:m['native_checks']['frame_geometry'][0]['geometry'].update(max_body_transform_error_m=2e-6))
    def test_ideal_target_substitution_rejected(self):self.rejected(lambda m:m['frames'][5]['people'][0]['canonical_state']['root_position'].__setitem__(2,.97))
    def test_visibility_not_promoted(self):self.rejected(lambda m:m['semantics'].update(visibility='visible'))
    def test_request_source_digest_mismatch_rejected(self):
        path=self.root/self.request_path;raw=path.read_bytes();v=core.strict_json(raw);v['source_sha256']='0'*64
        try:
            path.write_bytes(core.json_bytes(v))
            with self.assertRaises(ValueError):core.bind_inputs(self.root,fixture.Fixture.report_rel,schedule_file=self.request_path)
        finally:path.write_bytes(raw)
    def test_conflicting_selection_rejected(self):
        with self.assertRaises(ValueError):core.bind_inputs(self.root,fixture.Fixture.report_rel,[301,551,1101],schedule_file=self.request_path)
    def test_preview_embeds_one_shared_schedule(self):
        raw=core.preview_html(self.manifest).decode()
        self.assertEqual(raw.count('<canvas '),4);self.assertEqual(raw.count('id="scrub"'),1)
        self.assertIn('not detected or visible landmarks',raw);self.assertNotIn('http',raw)
        data=json.loads(raw.split('<script id="sequence-data" type="application/json">')[1].split('</script>')[0])
        self.assertEqual(len(data['frames']),25)
        for row in data['frames']:
            self.assertEqual(len({i['time_seconds'] for i in row['images']}),1)
            self.assertEqual(len({i['source_frame'] for i in row['images']}),1)
    def test_standalone_verifier_and_return_archive(self):
        path=self.root/'data/sequence_fixture/annotations.json';path.write_bytes(core.json_bytes(self.manifest))
        before={i['path']:core.sha_file(self.root/i['path']) for i in self.manifest['images']}
        try:
            proc=subprocess.run([sys.executable,'-B',str(RUNTIME/'verify.py'),'--project',str(self.root),
                  '--output-name','sequence_fixture','--bundle'],capture_output=True,text=True,timeout=60)
            self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
            with ZipFile(self.root/'data/sequence_fixture_return.zip') as z:
                self.assertEqual(len(z.namelist()),104);self.assertIsNone(z.testzip());self.assertIn(self.request_path,z.namelist())
            proc2=subprocess.run([sys.executable,'-B',str(RUNTIME/'verify.py'),'--project',str(self.root),
                  '--output-name','sequence_fixture'],capture_output=True,text=True,timeout=60)
            self.assertNotEqual(proc2.returncode,0);self.assertIn('Report exists',proc2.stdout)
            self.assertEqual(before,{i['path']:core.sha_file(self.root/i['path']) for i in self.manifest['images']})
        finally:
            for rel in ['data/sequence_fixture/annotations.json','data/sequence_fixture/report.json','data/sequence_fixture_return.zip']:
                (self.root/rel).unlink(missing_ok=True)


class ArchitectureTests(unittest.TestCase):
    def test_same_single_renderer_and_no_scene_rebuild(self):
        source=(RUNTIME/'capture.py').read_text();t=ast.parse(source)
        calls=[n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id for n in ast.walk(t)
               if isinstance(n,ast.Call) and isinstance(n.func,(ast.Attribute,ast.Name))]
        self.assertEqual(calls.count('render'),1)
        self.assertFalse(set(calls)&{'set_actor','build_scene','bake_samples','mj_step','save_as_mainfile','apply_lighting'})
        self.assertIn('audit_actor',calls);self.assertIn('verify_stage_loaded',calls)
    def test_tolerances_unchanged(self):
        self.assertEqual(core.GEOMETRY_TOLERANCE_M,1e-6);self.assertEqual(core.PROJECTION_TOLERANCE_PX,.002)
        self.assertEqual(core.DERIVED_PIXEL_TOLERANCE_PX,1e-8);self.assertEqual(core.KINEMATIC_TOLERANCE_M,1e-10)
    def test_no_dependency_install_or_network_in_launch(self):
        text=(Path(__file__).parent/'run.sh').read_text()
        for token in ['pip install','uv pip','curl ','wget ']:self.assertNotIn(token,text)
        self.assertIn('--disable-autoexec',text)


if __name__=='__main__':
    print('Sequence tests: actual recorded source math; constructed PNG/native witnesses, NOT native rendering.',flush=True)
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if r.wasSuccessful():print('STEP41_SEQUENCE_CONTRACT_TESTS_PASS',flush=True)
    raise SystemExit(not r.wasSuccessful())
