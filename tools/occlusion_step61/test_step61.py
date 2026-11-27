"""Actual accepted references + constructed RGB/native witnesses. No native render."""
from __future__ import annotations
import argparse
import copy
import importlib.util
import sys
import tempfile
import unittest
from unittest import mock
from dm61_common import *
from dm61_capture import verify_batch
from dm61_catalog import joined_catalog, check_catalog, witness_timeline, summarize_timeline
from dm61_measure import measure, recheck_measurements

parser=argparse.ArgumentParser();parser.add_argument('--project',default='.')
args,rest=parser.parse_known_args();ROOT=Path(args.project).expanduser().resolve()
M=None;D=None

def sources():
    global M,D
    if M is None:
        checkpoint(ROOT);M=bind(ROOT);D=accepted(ROOT,M)
    return M,D


class AcceptedSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.m,cls.d=sources()
    def test_checkpoint_exact(self):self.assertEqual(len(checkpoint(ROOT)),len(read(HERE,'checkpoint.json')['files']))
    def test_25_original_times(self):
        self.assertEqual(sorted(self.d['frames']),list(FRAMES))
        self.assertNotEqual(self.d['frames'][701]['truth']['time_seconds'],7.)
    def test_missing_is_exact_partition(self):
        self.assertEqual(len(MISSING_FRAMES),22)
        self.assertEqual(set(MISSING_FRAMES)|set(REUSED_FRAMES),set(FRAMES))
        self.assertFalse(set(MISSING_FRAMES)&set(REUSED_FRAMES))
    def test_exact_request_reused_no_new_path(self):
        self.assertEqual(read(ROOT,REQUEST),self.m['dm60_common'].camera_request())
        self.assertEqual(self.d['smoke']['camera_request_file'],REQUEST)
    def test_sparse_request_not_video(self):
        q=work_request(ROOT);self.assertIsNone(q['presentation_fps']);self.assertEqual(q['camera_order'],[CAMERA])
        self.assertEqual(q['source_frames'],list(MISSING_FRAMES))
    def test_no_rerender_of_original_three(self):self.assertEqual(REUSED_FRAMES,(701,749,797))
    def test_surface_addresses_are_original(self):
        plan=self.d['material_plan'];self.assertEqual(len(plan['samples']),828)
        self.assertTrue(all(w['sample_id'] in plan['samples'] for w in self.d['design']['witnesses']))
    def test_no_new_motion_or_sources(self):
        p=plan(ROOT);self.assertEqual(p['source_replacements'],[]);self.assertEqual(p['physics_steps'],0)
    def test_one_second_not_point96_presentation(self):
        p=plan(ROOT);self.assertEqual(p['presentation_duration_seconds'],1);self.assertEqual(p['presentation_fps'],25)
        self.assertAlmostEqual(self.d['frames'][797]['truth']['time_seconds']-self.d['frames'][701]['truth']['time_seconds'],.96)
    def test_one_capture_engine(self):
        text=safe(HERE,'workflow.py').read_text();self.assertEqual(text.count("'tools/capture_step40/capture.py'"),1)
        for s in ('bpy.ops.render','mj_step','save_as_mainfile','pip install'):
            self.assertNotIn(s,'\n'.join(p.read_text() for p in HERE.glob('dm61*.py')))
    def test_no_native_modules_imported(self):self.assertFalse(any(n in sys.modules for n in ('bpy','torch','mujoco')))
    def test_package_manifest(self):package_check()
    def test_sources_compile(self):
        for p in HERE.glob('*.py'):compile(p.read_text(),str(p),'exec')


class TimelineAlgebra(unittest.TestCase):
    def setUp(self):
        _,d=sources();self.design=d['design'];self.rows=[]
        for i,f in enumerate(FRAMES):
            self.rows.append({'source_frame':f,'time_seconds':d['frames'][f]['truth']['time_seconds'],'world_sample_id':str(f),
                'witnesses':{w['sample_id']:{'state':'exposed_sample','blocking_owner':None,
                     'supporting_observation_ids':['donor']} for w in self.design['witnesses']}})
        self.sid=self.design['witnesses'][0]['sample_id']
    def test_constant_run_no_invented_change(self):
        r=summarize_timeline(self.rows,self.design);self.assertEqual(len(r['witnesses'][0]['sampled_runs']),1)
        self.assertEqual(r['witnesses'][0]['adjacent_sample_changes'],[])
    def test_actual_state_changes_not_required_story(self):
        self.rows[7]['witnesses'][self.sid]['state']='occluded_same_dancer'
        self.rows[7]['witnesses'][self.sid]['blocking_owner']='dancer_002'
        r=summarize_timeline(self.rows,self.design);self.assertEqual(len(r['witnesses'][0]['adjacent_sample_changes']),2)
    def test_unresolved_preserved(self):
        self.rows[8]['witnesses'][self.sid]['state']='boundary_unresolved'
        r=summarize_timeline(self.rows,self.design);self.assertIn('boundary_unresolved',[x['state'] for x in r['witnesses'][0]['sampled_runs']])
    def test_exact_transition_is_unknown(self):
        self.rows[12]['witnesses'][self.sid]['state']='occluded_other_dancer'
        r=summarize_timeline(self.rows,self.design)
        self.assertTrue(all(x['exact_transition_time_s'] is None for x in r['witnesses'][0]['adjacent_sample_changes']))
    def test_change_brackets_actual_clock(self):
        self.rows[12]['witnesses'][self.sid]['state']='occluded_other_dancer'
        c=summarize_timeline(self.rows,self.design)['witnesses'][0]['adjacent_sample_changes'][0]
        self.assertEqual(c['previous_time_s'],self.rows[11]['time_seconds']);self.assertEqual(c['current_time_s'],self.rows[12]['time_seconds'])
    def test_missing_tick_rejected(self):
        with self.assertRaises(ValueError):summarize_timeline(self.rows[:-1],self.design)
    def test_reordered_tick_rejected(self):
        with self.assertRaises(ValueError):summarize_timeline(list(reversed(self.rows)),self.design)
    def test_changed_witness_rejected(self):
        self.rows[1]['witnesses']['different']=self.rows[1]['witnesses'].pop(self.sid)
        with self.assertRaises(ValueError):summarize_timeline(self.rows,self.design)
    def test_nonmonotone_clock_rejected(self):
        self.rows[1]['time_seconds']=self.rows[0]['time_seconds']
        with self.assertRaises(ValueError):summarize_timeline(self.rows,self.design)
    def test_nonfinite_clock_rejected(self):
        self.rows[1]['time_seconds']=float('nan')
        with self.assertRaises(ValueError):summarize_timeline(self.rows,self.design)
    def test_unknown_state_rejected(self):
        self.rows[1]['witnesses'][self.sid]['state']='visible_joint'
        with self.assertRaises(ValueError):summarize_timeline(self.rows,self.design)
    def test_no_source_mutation(self):
        old=encoded(self.rows);summarize_timeline(self.rows,self.design);self.assertEqual(encoded(self.rows),old)
    def test_missing_all_view_support_recorded(self):
        self.rows[7]['witnesses'][self.sid]['supporting_observation_ids']=[]
        r=summarize_timeline(self.rows,self.design);self.assertEqual(r['witnesses'][0]['unsupported_in_all_five_frames'],[FRAMES[7]])


class ConstructedSequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dm61_test_fixture import copy_inputs,prepare
        from dm61_review import render_page
        cls.m,cls.d=sources();cls.temp=tempfile.TemporaryDirectory(prefix='dancemotion-step61-test-')
        cls.addClassCleanup(cls.temp.cleanup);cls.root=Path(cls.temp.name)
        copy_inputs(ROOT,cls.root)
        cls.b,cls.ann=prepare(cls.root,cls.m)
        verify_batch(cls.root,cls.m,cls.d,cls.b)
        measure(cls.root,cls.d,cls.m,cls.ann)
        cls.cat=joined_catalog(cls.root,cls.d,cls.m)
        cls.counts,cls.trace=check_catalog(cls.root,cls.cat,cls.d,cls.m)
        cls.timeline=witness_timeline(cls.root,cls.cat,cls.d,cls.m)
        cls.html=render_page(cls.root,cls.cat,cls.d,cls.m,cls.timeline)
    def test_constructed_complete_batch(self):self.assertEqual(verify_batch(self.root,self.m,self.d,self.b)[1]['images'],22)
    def test_all_125_observations(self):self.assertEqual(len(self.cat.by_id),125)
    def test_same_single_occlusion_stream(self):
        ids={r['stream_id'] for o,r in self.cat.by_id.items() if self.cat.supervised(o)['view']['source_camera_id']==CAMERA}
        self.assertEqual(len(ids),1)
    def test_reused_all_103_unchanged(self):self.assertEqual(self.counts['reused_images'],103)
    def test_all_view_subsets(self):self.assertEqual(self.counts['camera_subsets'],775)
    def test_all_order_permutations(self):self.assertEqual(self.counts['order_permutations'],8125)
    def test_causal_histories(self):self.assertEqual(sum(len(x['packets']) for x in self.trace['scenarios']),75)
    def test_complete_targets_retained(self):self.assertTrue(self.counts['complete_targets_retained'])
    def test_image_only_input_unchanged(self):self.assertTrue(self.counts['image_input_boundary_unchanged'])
    def test_original_worlds_not_per_camera(self):self.assertEqual(self.cat.supervision['world_samples'],self.d['prior_catalog'].supervision['world_samples'])
    def test_old_mobile_capture_not_merged(self):
        self.assertNotIn('camera_mobile_001',{v['source_camera_id'] for v in self.cat.supervision['views'].values()})
    def test_25_witness_times_measured(self):self.assertEqual(len(self.timeline['samples']),25)
    def test_original_smoke_transition_retained(self):
        for w in self.d['design']['witnesses']:
            states=[self.timeline['samples'][i]['witnesses'][w['sample_id']]['state'] for i in (0,12,24)]
            self.assertEqual(states,self.d['design']['required_states'])
    def test_four_material_ids_not_reselected(self):
        want={w['sample_id'] for w in self.d['design']['witnesses']}
        self.assertTrue(all(set(r['witnesses'])==want for r in self.timeline['samples']))
    def test_reused_exposure_files_not_copied(self):
        files=list((self.root/WORK).glob('evidence_*.json'));self.assertEqual(len(files),22)
        self.assertFalse(any((self.root/WORK/f'evidence_{f:06d}.json').exists() for f in REUSED_FRAMES))
    def test_nothing_native_claimed_in_fixture(self):
        self.assertIn('CONSTRUCTED',read(self.root,'data/'+CAPTURE+'/report.json')['reverification_scope'])
    def test_synchronized_page_all_frames(self):
        text=self.html.decode();obj=strict(text.split('<script id="DATA" type="application/json">')[1].split('</script>')[0])
        self.assertEqual(len(obj['frames']),25);self.assertTrue(all(len(f['views'])==5 for f in obj['frames']))
    def test_page_has_no_observer_model(self):self.assertIn(b'SUPERVISOR_DIAGNOSTIC_NOT_MODEL_INPUT',self.html)
    def test_no_interpolation_claim(self):self.assertEqual(self.timeline['interpolation'],'none')
    def test_false_no_hit_rejected_by_recompute(self):
        f=MISSING_FRAMES[0];rel=WORK+f'/evidence_{f:06d}.json';p=safe(self.root,rel);old=p.read_bytes()
        summary_path=safe(self.root,WORK+'/measurements.json');old_summary=summary_path.read_bytes()
        try:
            r=strict(old);v=next(iter(r['views'].values()));sid=next(iter(v['surface_samples']));v['surface_samples'][sid]['state']='exposed_sample'
            # Also change distance so corruption cannot accidentally equal the original state.
            v['surface_samples'][sid]['target_distance_m']+=.1;p.write_bytes(encoded(r))
            s=strict(old_summary);s['samples'][0]['evidence_sha256']=sha(p);summary_path.write_bytes(encoded(s))
            with self.assertRaises(ValueError):recheck_measurements(self.root,self.d,self.m,self.ann)
        finally:p.write_bytes(old);summary_path.write_bytes(old_summary)
    def corrupt_capture(self,change):
        path=safe(self.root,'data/'+CAPTURE+'/annotations.json');old=path.read_bytes()
        try:
            a=strict(old);change(a);path.write_bytes(encoded(a))
            with self.assertRaises((ValueError,KeyError,TypeError,IndexError)):verify_batch(self.root,self.m,self.d,self.b)
        finally:path.write_bytes(old)
    def test_changed_capture_timestamp_rejected(self):self.corrupt_capture(lambda a:a['images'][0].update(time_seconds=7.04))
    def test_changed_camera_calibration_rejected(self):self.corrupt_capture(lambda a:a['camera_samples']['705'][CAMERA]['native_signature']['matrix_world'][0].__setitem__(3,9.))
    def test_missing_frame_rejected(self):self.corrupt_capture(lambda a:a['images'].pop())
    def test_wrong_reused_frame_in_new_batch_rejected(self):self.corrupt_capture(lambda a:a['selected_source_frames'].__setitem__(0,701))
    def test_fabricated_image_projection_rejected(self):
        def change(a):
            j=next(iter(a['images'][0]['people'][0]['joints'].values()));j['pixel_xy'][0]+=1
        self.corrupt_capture(change)
    def test_wrong_identity_rejected(self):self.corrupt_capture(lambda a:a['images'][0]['people'][0].update(id='dancer_bad'))
    def test_geometry_budget_not_relaxed(self):
        self.assertEqual(self.m['capture_core'].GEOMETRY_TOLERANCE_M,1e-6)
    def test_actual_prior_files_not_changed(self):checkpoint(self.root);checkpoint(ROOT)


class FileBoundaries(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name);(self.root/'data').mkdir()
    def workflow(self):
        spec=importlib.util.spec_from_file_location('step61_test_workflow',HERE/'workflow.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
    def test_create_only(self):
        p=self.root/'x';publish(p,b'old')
        with self.assertRaises(FileExistsError):publish(p,b'new')
        self.assertEqual(p.read_bytes(),b'old')
    def test_json_duplicate_rejected(self):
        with self.assertRaises(ValueError):strict('{"a":1,"a":2}')
    def test_json_nonfinite_rejected(self):
        for s in ('NaN','Infinity','1e999'):
            with self.assertRaises(ValueError):strict(s)
    def test_escape_paths_rejected(self):
        for s in ('../x','a/../x','/tmp/a','a//b','a\\b'):
            with self.assertRaises(ValueError):safe(self.root,s,False)
    def test_symlink_parent_refused(self):
        (self.root/'alias').symlink_to(self.root/'data',target_is_directory=True)
        with self.assertRaises(ValueError):safe(self.root,'alias/x',False)
    def test_occupied_guard_precedes_everything(self):
        (self.root/WORK).mkdir();w=self.workflow()
        with mock.patch.object(w,'checkpoint') as ck:
            with self.assertRaises(ValueError):w.run(self.root)
            ck.assert_not_called()
        self.assertEqual(list((self.root/'data').glob('*failure*')),[])
    def test_early_failure_report_no_output_reservation(self):
        w=self.workflow()
        with mock.patch.object(w,'package_check',side_effect=ValueError('constructed early stop')):
            with self.assertRaisesRegex(ValueError,'constructed early stop'):w.run(self.root)
        self.assertFalse((self.root/WORK).exists());paths=list((self.root/'data').glob('occlusion_step61_preflight_failure.*.json'))
        self.assertEqual(len(paths),1);self.assertEqual(strict(paths[0].read_bytes())['status'],'STEP61_PREFLIGHT_FAILED')
    def test_early_reports_unique(self):
        w=self.workflow();w.failure(self.root,ValueError('a'),False);w.failure(self.root,ValueError('b'),False)
        self.assertEqual(len(list((self.root/'data').glob('*failure.*.json'))),2)
    def test_late_failure_preserves_partial(self):
        w=self.workflow();(self.root/WORK).mkdir();p=self.root/WORK/'partial';p.write_bytes(b'keep')
        w.failure(self.root,ValueError('late'),True);self.assertEqual(p.read_bytes(),b'keep')
        self.assertEqual(read(self.root,WORK+'/failure.json')['status'],'STEP61_EXECUTION_FAILED')
    def test_diagnostic_error_does_not_replace_original(self):
        w=self.workflow()
        with (mock.patch.object(w,'package_check',side_effect=ValueError('original')),
              mock.patch.object(w.tempfile,'mkstemp',side_effect=OSError('write error'))):
            with self.assertRaisesRegex(ValueError,'original'):w.run(self.root)
    def test_fixture_does_not_hardlink(self):
        text=safe(HERE,'dm61_test_fixture.py').read_text();self.assertNotIn('os.link',text);self.assertIn('shutil.copyfile',text)
    def test_failure_cannot_be_success_bundle(self):
        w=self.workflow();(self.root/WORK).mkdir();publish(self.root/WORK/'report.json',{'status':'FAILED'})
        with self.assertRaises(ValueError):w.return_packet(self.root)


if __name__=='__main__':
    print('Accepted source data with CONSTRUCTED missing-view PNG/native witnesses; not native Step61 rendering.',flush=True)
    program=unittest.main(argv=[sys.argv[0]]+rest,verbosity=2,exit=False)
    if not program.result.wasSuccessful():raise SystemExit(1)
    print(f'STEP61_CONTRACT_TESTS_PASS tests={program.result.testsRun}',flush=True)
