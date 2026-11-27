"""Actual retained meshes and reference contracts. No new Blender render evidence."""
from __future__ import annotations
import argparse, ast, copy, importlib.util, math, sys, tempfile, unittest
from unittest import mock
from dm60_common import *
from dm60_plan import qualification, validate_transition, request_bundle

P=argparse.ArgumentParser();P.add_argument('--project',default='.');args,rest=P.parse_known_args()
ROOT=Path(args.project).expanduser().resolve()
M=None;D=None;Q=None

def setup_sources():
    global M,D,Q
    if M is None:
        checkpoint(ROOT);M=bind(ROOT);D=accepted(ROOT,M);Q=qualification(ROOT,D,M)


class AcceptedScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):setup_sources()
    def test_source_hashes(self):self.assertEqual(len(checkpoint(ROOT)),461)
    def test_only_three_new_times(self):self.assertEqual(FRAMES,(701,749,797))
    def test_one_new_stream_not_replacement(self):
        self.assertNotIn(CAMERA,[v['camera_id'] for v in D['views'].values()])
    def test_camera_path_spans_original_exact_clock(self):
        knots=camera_request()['added_cameras'][0]['trajectory']['knots']
        self.assertEqual([k['time_seconds'] for k in knots],[D['frames'][f]['truth']['time_seconds'] for f in (701,717,781,797)])
    def test_camera_only_recipe(self):
        r=camera_request();self.assertEqual(r['camera_order'],[CAMERA]);self.assertEqual(len(r['added_cameras']),1)
        self.assertEqual(r['baseline_annotations'],'data/capture_step52_sequence/annotations.json')
    def test_constant_optics_unchanged(self):
        self.assertEqual(camera_request()['added_cameras'][0]['optics'],read(ROOT,'data/camera_step57/camera_request.json')['added_cameras'][0]['optics'])
    def test_complete_path_framing(self):
        r=Q['framing_and_clearance'];self.assertEqual(r['samples'],25);self.assertEqual(r['box_corner_checks'],400)
        self.assertGreater(r['minimum_normalized_margin'],.18);self.assertGreaterEqual(r['minimum_camera_center_clearance_m'],1.)
    def test_same_four_material_addresses(self):
        self.assertEqual(len(Q['locked_witnesses']),4)
        parts={D['material_plan']['samples'][w['sample_id']]['primitive'] for w in recipe()['witnesses']}
        self.assertEqual(parts,{'right_knee_to_right_ankle','chest_to_left_shoulder','pelvis_volume','lumbar_to_thoracic'})
    def test_all_four_transition_and_fixed_donors(self):
        self.assertEqual(len(validate_transition(Q['selected_new_view_records'],Q['complementary_fixed_records'])),4)
    def test_other_person_in_front_not_endpoint_tie(self):
        self.assertGreater(min(w['blocking_distance_before_target_m'] for w in Q['locked_witnesses']),2.)
    def test_all_saved_frames_checked_not_rendered(self):
        self.assertEqual([r['source_frame'] for r in Q['trace']],list(PATH_FRAMES))
        self.assertEqual(sum(r['rgb_captured_for_new_view'] for r in Q['trace']),3)
    def test_original_clocks_not_nominal(self):
        self.assertNotEqual(D['frames'][701]['truth']['time_seconds'],7.)
        self.assertEqual(Q['trace'][0]['time_seconds'],D['frames'][701]['truth']['time_seconds'])
    def test_no_pose_edit(self):
        b=request_bundle(ROOT,D,M)
        for f in FRAMES:self.assertEqual(b['clip']['frames'][f-1],D['frames'][f]['source'])
    def test_recipe_does_not_mutate(self):
        r=camera_request();r['added_cameras'][0]['id']='bad';self.assertEqual(camera_request()['added_cameras'][0]['id'],CAMERA)
    def test_no_native_engine_imported(self):
        self.assertFalse(any(n in sys.modules for n in ['bpy','mujoco','torch']))
    def test_no_second_renderer_or_physics_loop(self):
        text='\n'.join(p.read_text() for p in HERE.glob('dm60*.py'))
        for s in ['bpy.ops.render','mj_step','save_as_mainfile','pip install']:self.assertNotIn(s,text)
    def test_package_manifest(self):package_check()
    def test_sources_compile(self):
        for p in HERE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    def test_source_replacements_empty(self):self.assertEqual(Q['source_replacements'],[])
    def test_perfect_targets_remain_supervision(self):
        for f in FRAMES:
            truth=D['frames'][f]['truth'];self.assertEqual(len(truth['people']),2)
            self.assertTrue(all(len(p['joints_world_m'])==32 for p in truth['people']))


class TransitionRejects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):setup_sources()
    def setUp(self):
        self.new=copy.deepcopy(Q['selected_new_view_records']);self.old=copy.deepcopy(Q['complementary_fixed_records'])
        self.w=recipe()['witnesses'][0];self.sid=self.w['sample_id']
    def reject(self):
        with self.assertRaises(ValueError):validate_transition(self.new,self.old)
    def test_wrong_blocker(self):self.new[749][self.sid]['hit']['owner_id']='dancer_002';self.reject()
    def test_self_obstruction_not_cross_person(self):self.new[749][self.sid]['state']='occluded_same_dancer';self.reject()
    def test_same_part_not_cross_person(self):self.new[749][self.sid]['state']='occluded_same_part';self.reject()
    def test_no_initial_exposure(self):self.new[701][self.sid]['state']='occluded_other_dancer';self.reject()
    def test_no_reappearance(self):self.new[797][self.sid]['state']='occluded_other_dancer';self.reject()
    def test_unresolved_is_not_seen(self):self.new[701][self.sid]['state']='boundary_unresolved';self.reject()
    def test_out_of_frame_is_not_occlusion(self):self.new[749][self.sid]['state']='outside_camera_domain';self.reject()
    def test_missing_frame(self):self.new.pop(749);self.reject()
    def test_reordered_clock(self):self.new=dict(reversed(list(self.new.items())));self.reject()
    def test_no_donor_exposure(self):self.old[749][self.w['fixed_donor']][self.sid]['state']='occluded_same_part';self.reject()
    def test_donor_wrong_owner(self):self.old[749][self.w['fixed_donor']][self.sid]['hit']['owner_id']='dancer_001';self.reject()
    def test_near_tie_not_blocking(self):self.new[749][self.sid]['hit']['distance_before_target_m']=1e-8;self.reject()
    def test_missing_hit_not_blocking(self):self.new[749][self.sid]['hit']=None;self.reject()
    def test_before_wrong_owner(self):self.new[701][self.sid]['hit']['owner_id']='dancer_001';self.reject()
    def test_duplicate_target_rejected(self):
        d=recipe();d['witnesses'].append(d['witnesses'][0]);
        with self.assertRaises(ValueError):validate_transition(self.new,self.old,d)
    def test_validation_does_not_mutate(self):
        before=encoded([self.new,self.old]);validate_transition(self.new,self.old);self.assertEqual(encoded([self.new,self.old]),before)


class FileBoundaries(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name);(self.root/'data').mkdir()
    def test_create_only(self):
        p=self.root/'x';publish(p,b'old')
        with self.assertRaises(FileExistsError):publish(p,b'new')
        self.assertEqual(p.read_bytes(),b'old')
    def test_duplicate_json_rejected(self):
        with self.assertRaises(ValueError):strict('{"a":1,"a":2}')
    def test_nonfinite_json_rejected(self):
        for v in ['NaN','Infinity','1e999']:
            with self.assertRaises(ValueError):strict(v)
    def test_path_escape_rejected(self):
        for p in ['../secret','a/../b','/absolute','a//b','a\\b']:
            with self.assertRaises(ValueError):safe(self.root,p,False)
    def test_symlink_parent_rejected(self):
        (self.root/'link').symlink_to(self.root/'data',target_is_directory=True)
        with self.assertRaises(ValueError):safe(self.root,'link/x',False)
    def test_occupied_preserved(self):
        p=safe(self.root,WORK,False);p.mkdir();publish(p/'keep',b'old')
        with self.assertRaises(ValueError):guard(self.root)
        self.assertEqual((p/'keep').read_bytes(),b'old')
    def workflow(self):
        spec=importlib.util.spec_from_file_location('step60_workflow_test',HERE/'workflow.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
    def test_guard_precedes_work(self):
        safe(self.root,WORK,False).mkdir();w=self.workflow()
        with mock.patch.object(w,'checkpoint') as check:
            with self.assertRaises(ValueError):w.run(self.root)
            check.assert_not_called()
    def test_preflight_report_without_output_directory(self):
        w=self.workflow()
        try:raise ValueError('constructed preflight stop')
        except ValueError as e:w.failure(self.root,e,False)
        fs=list((self.root/'data').glob('occlusion_step60_preflight_failure.*.json'))
        self.assertEqual(len(fs),1);self.assertEqual(strict(fs[0].read_bytes())['status'],'STEP60_PREFLIGHT_FAILED')
        self.assertFalse(safe(self.root,WORK,False).exists())
    def test_repeated_preflight_reports_preserved(self):
        w=self.workflow();w.failure(self.root,ValueError('one'),False);w.failure(self.root,ValueError('two'),False)
        self.assertEqual(len(list((self.root/'data').glob('occlusion_step60_preflight_failure.*.json'))),2)
    def test_execution_report_keeps_partial(self):
        p=safe(self.root,WORK,False);p.mkdir();publish(p/'partial',b'evidence');w=self.workflow();w.failure(self.root,ValueError('stop'),True)
        self.assertTrue((p/'failure.json').is_file());self.assertEqual((p/'partial').read_bytes(),b'evidence')
    def test_no_hardlink_fixture_strategy(self):
        self.assertNotIn('os.link',(HERE/'test_fixture.py').read_text())
    def test_log_error_does_not_hide_original(self):
        w=self.workflow()
        with mock.patch.object(w.tempfile,'mkstemp',side_effect=OSError('disk full')):
            w.failure(self.root,ValueError('original'),False)


if __name__=='__main__':
    print('Actual accepted geometry plus constructed corruptions; NOT new native Step60 rendering.',flush=True)
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]);r=unittest.TextTestRunner(verbosity=2).run(suite)
    if not r.wasSuccessful():raise SystemExit(1)
    print(f'STEP60_CONTRACT_TESTS_PASS tests={r.testsRun}',flush=True)
