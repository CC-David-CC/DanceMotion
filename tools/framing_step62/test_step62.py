"""Actual accepted poses/meshes plus CONSTRUCTED RGB and native witnesses."""
from __future__ import annotations
import argparse,copy,json,math,shutil,sys,tempfile,unittest
from pathlib import Path
from unittest import mock
from dm62_common import *
from dm62_domain import clip_triangle,polygon_area,planes,measure_domain,check_design

p=argparse.ArgumentParser();p.add_argument('--project',default='.');args,rest=p.parse_known_args();ROOT=Path(args.project).resolve()
M=bind(ROOT);DATA=accepted(ROOT,M);CORE=M['capture_core'];CAMS=M['capture_cameras'];B=request_bundle(ROOT,M)


class CameraContracts(unittest.TestCase):
    def test_accepted_step61(self):self.assertEqual(read(ROOT,'data/occlusion_step61/report.json')['status'],'CROSS_PERSON_OCCLUSION_SEQUENCE_VERIFIED')
    def test_original_people_and_timestamps(self):
        self.assertEqual([DATA['frames'][f]['truth']['time_seconds'] for f in FRAMES],[B['clip']['frames'][f-1]['time_seconds'] for f in FRAMES])
        self.assertTrue(all(len(DATA['frames'][f]['truth']['people'])==2 for f in FRAMES))
    def test_no_clock_rounding(self):self.assertNotEqual(DATA['frames'][737]['truth']['time_seconds'],7.36)
    def test_one_fixed_position(self):
        self.assertEqual({tuple(CAMS.location_at(request()['added_cameras'][0]['trajectory'],DATA['frames'][f]['truth']['time_seconds'])) for f in PATH_FRAMES},{(4.,-4.,2.2)})
    def test_constant_optics(self):
        sigs=[CAMS.planned_signature(B,DATA['frames'][f]['source'],CAMERA) for f in PATH_FRAMES]
        self.assertTrue(all({k:v for k,v in s.items() if k!='matrix_world'}==request()['added_cameras'][0]['optics'] for s in sigs))
    def test_return_pose_not_return_world(self):
        self.assertEqual(CAMS.planned_signature(B,DATA['frames'][701]['source'],CAMERA),CAMS.planned_signature(B,DATA['frames'][797]['source'],CAMERA))
        self.assertNotEqual(DATA['frames'][701]['world_id'],DATA['frames'][797]['world_id'])
    def test_request_versioned(self):self.assertEqual(CAMS.validate_request(request(),B),request())
    def test_unknown_request_field(self):
        r=request();r['ignore_checks']=True
        with self.assertRaises(ValueError):CAMS.validate_request(r,B)
    def test_unknown_requirement_camera(self):
        r=request();r['framing_requirements']={'foreign':.03}
        with self.assertRaises(ValueError):CAMS.validate_request(r,B)
    def test_requirement_cannot_relax_legacy_margin(self):
        r=request();r['framing_requirements']={CAMERA:-1}
        with self.assertRaises(ValueError):CAMS.validate_request(r,B)
    def test_original_fixed_cameras_stay_strict(self):
        self.assertTrue(all(CAMS.framing_margin(B,n)==.03 for n in FIXED))
    def test_new_camera_has_measured_framing_not_full_promise(self):self.assertIsNone(CAMS.framing_margin(B,CAMERA))
    def test_full_body_constraint_rejects_lookaway(self):
        b=copy.deepcopy(B);b['camera_request']['framing_requirements']={CAMERA:.03}
        with self.assertRaises(ValueError):CAMS.sampled_clearance(b,[b['clip']['frames'][749-1]])
    def test_legacy_request_stays_full(self):
        b=copy.deepcopy(B);r=read(ROOT,'data/occlusion_step60/camera_request.json');b['camera_request']=CAMS.validate_request(r,b)
        self.assertEqual(CAMS.framing_margin(b,'camera_occlusion_001'),.03)
        self.assertEqual(CAMS.sampled_clearance(b,[b['clip']['frames'][f-1] for f in PATH_FRAMES])['samples'],25)
    def test_legacy_translation_exact(self):
        r=read(ROOT,'data/occlusion_step60/camera_request.json')['added_cameras'][0];p=r['trajectory']
        for f in PATH_FRAMES:
            t=DATA['frames'][f]['truth']['time_seconds'];ks=p['knots']
            for a,b in zip(ks,ks[1:]):
                if a['time_seconds']<=t<=b['time_seconds']:
                    u=(t-a['time_seconds'])/(b['time_seconds']-a['time_seconds']);s=u*u*u*(10+u*(-15+6*u))
                    loc=[x+(y-x)*s for x,y in zip(a['location_m'],b['location_m'])];break
            self.assertEqual(CAMS.ideal_signature(r,t)['matrix_world'],CAMS.look_at(loc,p['target_m']))
    def test_bad_clock(self):
        r=request();r['added_cameras'][0]['trajectory']['knots'][1]['time_seconds']=0
        with self.assertRaises(ValueError):CAMS.validate_request(r,B)
    def test_singular_target(self):
        r=request();k=r['added_cameras'][0]['trajectory']['knots'][0];k['target_m']=k['location_m']
        with self.assertRaises(ValueError):CAMS.validate_request(r,B)
    def test_wrong_source(self):
        r=request();r['source_sha256']='0'*64
        with self.assertRaises(ValueError):CAMS.validate_request(r,B)
    def test_fixed_camera_cannot_be_replaced(self):
        r=request();r['added_cameras'][0]['id']='room_NE'
        with self.assertRaises(ValueError):CAMS.validate_request(r,B)
    def test_input_immutable(self):
        r=request();b=copy.deepcopy(r);CAMS.validate_request(r,B);self.assertEqual(r,b)
    def test_off_image_projection_not_clamped(self):
        cal=CORE.calibration(CAMS.planned_signature(B,DATA['frames'][749]['source'],CAMERA));p=DATA['frames'][749]['truth']['people'][0]['joints_world_m']['head'];v=CORE.project(p,cal)
        self.assertFalse(v['in_image']);self.assertTrue(v['within_clip']);self.assertTrue(v['pixel_xy'][0]<0 or v['pixel_xy'][0]>=1280)
    def test_behind_camera_remains_explicitly_unsupported(self):
        cal=CORE.calibration(CAMS.planned_signature(B,DATA['frames'][701]['source'],CAMERA));mat=cal['native_signature']['matrix_world'];p=[r[3]+r[2] for r in mat[:3]]
        with self.assertRaises(ValueError):CORE.project(p,cal)


class FrustumGeometry(unittest.TestCase):
    def setUp(self):
        sig=copy.deepcopy(request()['added_cameras'][0]['optics']);sig['matrix_world']=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];self.cal=CORE.calibration(sig)
    def ge(self,tri):return {'vertices':tri,'triangles':[[0,1,2]],'owners':['actor']}
    def test_triangle_inside(self):self.assertEqual(measure_domain(self.ge([[-.2,-.2,-5],[.2,-.2,-5],[0,.2,-5]]),self.cal)['relation'],'full')
    def test_triangle_outside(self):self.assertEqual(measure_domain(self.ge([[20,0,-5],[21,0,-5],[20,1,-5]]),self.cal)['relation'],'outside')
    def test_large_triangle_all_vertices_outside_crosses(self):
        r=measure_domain(self.ge([[-20,-20,-5],[20,-20,-5],[0,20,-5]]),self.cal)['actors']['actor']
        self.assertEqual(r['vertices_inside_frustum'],0);self.assertEqual(r['relation'],'partial');self.assertEqual(r['positive_area_triangles'],1)
    def test_partial_cut(self):self.assertEqual(measure_domain(self.ge([[0,0,-5],[10,0,-5],[0,1,-5]]),self.cal)['relation'],'partial')
    def test_near_plane_clips(self):self.assertEqual(measure_domain(self.ge([[0,0,-.02],[.1,0,-1],[0,.1,-1]]),self.cal)['relation'],'partial')
    def test_near_only_outside(self):self.assertEqual(measure_domain(self.ge([[0,0,-.01],[.001,0,-.01],[0,.001,-.01]]),self.cal)['relation'],'outside')
    def test_far_outside(self):self.assertEqual(measure_domain(self.ge([[0,0,-200],[1,0,-200],[0,1,-200]]),self.cal)['relation'],'outside')
    def test_touch_boundary_is_not_empty_proof(self):
        p=planes(self.cal);x=1280/2/(1280*20/36)*5
        r=measure_domain(self.ge([[x,0,-5],[x+1,0,-5],[x,1,-5]]),self.cal)['actors']['actor']
        self.assertGreater(r['intersecting_triangles'],0)
    def test_winding_does_not_change_domain(self):
        tri=[[0,0,-5],[10,0,-5],[0,1,-5]];self.assertEqual(measure_domain(self.ge(tri),self.cal),measure_domain(self.ge(list(reversed(tri))),self.cal))
    def test_scene_not_mutated(self):
        ge=self.ge([[0,0,-5],[10,0,-5],[0,1,-5]]);old=copy.deepcopy(ge);measure_domain(ge,self.cal);self.assertEqual(ge,old)
    def test_behind_not_fake_pixel(self):
        with self.assertRaises(ValueError):measure_domain(self.ge([[0,0,5],[1,0,5],[0,1,5]]),self.cal)
    def test_nonfinite_triangle(self):
        with self.assertRaises(ValueError):clip_triangle([[0,0,1],[math.nan,1,1],[1,0,1]],planes(self.cal))
    def test_zero_area_triangle_not_positive_surface(self):self.assertEqual(polygon_area([[0,0,0],[1,0,0],[2,0,0]]),0)


class ConstructedCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dm62_fixture import stage_inputs,construct
        from dm62_measure import qualification,measure
        cls.temp=tempfile.TemporaryDirectory(prefix='dm62-constructed-');cls.addClassCleanup(cls.temp.cleanup);cls.root=Path(cls.temp.name)
        stage_inputs(ROOT,cls.root);cls.b,cls.ann=construct(cls.root,M);cls.data=accepted(cls.root,M)
        cls.q=qualification(cls.root,cls.data,M);publish(safe(cls.root,WORK+'/qualification.json',False),cls.q)
        cls.measured=measure(cls.root,cls.data,M,cls.ann)
        from dm62_catalog import catalog,check_reader
        cls.cat=catalog(cls.root,cls.data,M);cls.counts,cls.trace=check_reader(cls.root,cls.cat,cls.data,M,cls.measured)
    def verify(self,ann=None,b=None):return CORE.verify_annotations(self.root,self.ann if ann is None else ann,self.b if b is None else b)
    def test_constructed_complete_not_render_claim(self):self.assertEqual(self.verify()['images'],4)
    def test_four_selected_instants(self):self.assertEqual(self.ann['selected_source_frames'],list(FRAMES))
    def test_empty_rgb_still_real_input(self):self.assertEqual(self.trace[2]['current_view_count'],5);self.assertEqual(self.trace[2]['framing_view_exposed_samples'],0)
    def test_full_partial_outside_return_actual_meshes(self):self.assertEqual([r['domain']['relation'] for r in self.measured['framing']],['full','partial','outside','full'])
    def test_partial_cuts_one_person(self):self.assertEqual(self.measured['framing'][1]['domain']['actors']['dancer_001']['relation'],'partial')
    def test_partial_other_person_outside(self):self.assertEqual(self.measured['framing'][1]['domain']['actors']['dancer_002']['relation'],'outside')
    def test_empty_no_triangle_not_only_joint_test(self):self.assertTrue(all(r['intersecting_triangles']==0 for r in self.measured['framing'][2]['domain']['actors'].values()))
    def test_all_64_joint_labels_retained_in_empty_image(self):self.assertEqual(sum(len(p['joints']) for p in self.ann['images'][2]['people']),64)
    def test_no_clamped_labels(self):
        a=copy.deepcopy(self.ann);j=next(iter(a['images'][2]['people'][0]['joints'].values()));j['pixel_xy'][0]=0
        with self.assertRaises(ValueError):self.verify(a)
    def test_false_in_image_rejected(self):
        a=copy.deepcopy(self.ann);next(iter(a['images'][2]['people'][0]['joints'].values()))['in_image']=True
        with self.assertRaises(ValueError):self.verify(a)
    def test_drop_hidden_person_rejected(self):
        a=copy.deepcopy(self.ann);a['images'][2]['people'].pop()
        with self.assertRaises(ValueError):self.verify(a)
    def test_changed_time_rejected(self):
        a=copy.deepcopy(self.ann);a['images'][2]['time_seconds']+=.01
        with self.assertRaises(ValueError):self.verify(a)
    def test_changed_camera_signature_rejected(self):
        a=copy.deepcopy(self.ann);a['camera_samples']['749'][CAMERA]['native_signature']['matrix_world'][0][3]+=.001
        with self.assertRaises(ValueError):self.verify(a)
    def test_native_projection_drift_rejected(self):
        a=copy.deepcopy(self.ann);next(iter(a['images'][2]['native_witness']['projected_joint_pixels']['dancer_001'].values()))[0]+=.01
        with self.assertRaises(ValueError):self.verify(a)
    def test_fixed_camera_unchanged_check(self):
        a=copy.deepcopy(self.ann);a['native_checks']['camera_addition']['samples'][2]['original_snapshot']['cameras']['room_NE']['lens']=30
        with self.assertRaises(ValueError):self.verify(a)
    def test_geometry_limit_not_relaxed(self):
        a=copy.deepcopy(self.ann);a['native_checks']['frame_geometry'][0]['geometry']['max_body_transform_error_m']=1.1e-6
        with self.assertRaises(ValueError):self.verify(a)
    def test_clipped_view_cannot_claim_full_requirement(self):
        b=copy.deepcopy(self.b);b['camera_request']['framing_requirements']={CAMERA:.03};a=copy.deepcopy(self.ann);a['camera_request']=copy.deepcopy(b['camera_request'])
        with self.assertRaises(ValueError):self.verify(a,b)
    def test_old_three_frame_smoke_contract_unchanged(self):
        with self.assertRaises(ValueError):CORE.parse_frames('701,737,749,797')
    def test_catalog_counts_and_subsets(self):self.assertEqual((self.counts['images'],self.counts['camera_subsets'],self.counts['order_permutations']),(20,124,1300))
    def test_complete_world_does_not_change_with_camera(self):self.assertTrue(self.counts['complete_targets_retained'])
    def test_empty_view_adds_no_direct_sample_evidence(self):
        self.assertGreater(self.trace[2]['all_view_exposed_samples'],0);self.assertEqual(self.trace[2]['framing_view_exposed_samples'],0)
    def test_no_views_has_no_exposure(self):self.assertTrue(all(r['empty_selection_exposed_samples']==0 for r in self.trace))
    def test_sources_and_images_unchanged(self):
        self.assertEqual(self.ann['recording_instances'],read(self.root,BASE)['recording_instances']);checkpoint(self.root)
    def test_wrong_domain_cannot_pass(self):
        bad=copy.deepcopy(self.measured['framing']);bad[2]['domain']['relation']='full'
        with self.assertRaises(ValueError):check_design(bad,design())
    def test_wrong_empty_vertex_only_claim_rejected(self):
        bad=copy.deepcopy(self.measured['framing']);bad[2]['domain']['actors']['dancer_001']['intersecting_triangles']=1
        with self.assertRaises(ValueError):check_design(bad,design())
    def test_recompute_full_pipeline(self):
        # Cold process: the fixture must load its OWN copied dependency graph.
        # Never relax the production foreign-module guard to accommodate tests.
        import subprocess
        code = """import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from dm62_common import bind,request_bundle
from dm62_verify import verify
from dm62_workflow import return_packet
root=Path(sys.argv[2]);m=bind(root);b=request_bundle(root,m)
r=verify(root,True,bundle=b)
assert verify(root,False,bundle=b)==r
return_packet(root)
"""
        subprocess.run([sys.executable,'-B','-c',code,str(HERE),str(self.root)],check=True,cwd=self.root)
        self.assertEqual(read(self.root,WORK+'/report.json')['status'],'PARTIAL_EMPTY_VIEW_SMOKE_VERIFIED')
        self.assertTrue(safe(self.root,RETURN).is_file())
    def test_viewer_keeps_unclamped_coordinate_records(self):
        from dm62_review import render_page
        raw=render_page(self.root,self.cat,self.data,M,self.measured,self.trace)
        self.assertIn(b'Looking away',raw);self.assertIn(b'current_view_count',raw);self.assertIn(b'outside_image',raw)
    def test_material_outside_is_not_environment_hit(self):
        ev=read(self.root,WORK+'/evidence_000749.json');r=next(iter(ev['views'].values()))
        self.assertTrue(all(x['state']=='outside_camera_domain' and x['hit'] is None for x in r['surface_samples'].values()))


class FileBoundaries(unittest.TestCase):
    def test_package_manifest(self):package_check()
    def test_compile(self):
        for p in HERE.rglob('*.py'):compile(p.read_text(),str(p),'exec')
    def test_source_scope_three_replacements(self):self.assertEqual(set(read(HERE,'migration.json')['files']),{'tools/capture_step40/'+x for x in ('capture.py','capture_core.py','capture_cameras.py')})
    def test_single_native_render_loop(self):
        self.assertNotIn('bpy.ops.render',safe(HERE,'dm62_workflow.py').read_text());self.assertEqual(safe(HERE,'payload/capture.py').read_text().count('bpy.ops.render.render('),1)
    def test_safe_path(self):
        for path in ('../outside','/tmp/out','data/../out'):
            with self.assertRaises(ValueError):safe(ROOT,path,False)
    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td);(r/'link').symlink_to('/tmp')
            with self.assertRaises(ValueError):safe(r,'link/out',False)
    def test_strict_json(self):
        for value in ('{"x":1,"x":2}','{"x":NaN}','{"x":1e999}'):
            with self.assertRaises(ValueError):strict(value)
    def test_create_only(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'f';publish(p,b'old')
            with self.assertRaises(FileExistsError):publish(p,b'new')
            self.assertEqual(p.read_bytes(),b'old')
    def test_fixture_never_hardlinks(self):self.assertNotIn('os.link(',safe(HERE,'dm62_fixture.py').read_text())
    def test_occupied_guard(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td);(r/WORK).mkdir(parents=True)
            with self.assertRaises(ValueError):guard(r)
    def test_early_failure_report_is_unique(self):
        from dm62_workflow import failure
        with tempfile.TemporaryDirectory() as td:
            r=Path(td);(r/'data').mkdir();failure(r,ValueError('one'),False);failure(r,ValueError('two'),False)
            self.assertEqual(len(list((r/'data').glob('framing_step62_preflight_failure.*.json'))),2);self.assertFalse((r/WORK).exists())
    def test_late_failure_preserves_partial(self):
        from dm62_workflow import failure
        with tempfile.TemporaryDirectory() as td:
            r=Path(td);(r/WORK).mkdir(parents=True);(r/WORK/'partial').write_bytes(b'keep');failure(r,ValueError('stop'),True)
            self.assertEqual((r/WORK/'partial').read_bytes(),b'keep');self.assertTrue((r/WORK/'failure.json').is_file())
    def test_diagnostic_error_retains_original(self):
        from dm62_workflow import failure
        with mock.patch('dm62_workflow.tempfile.mkstemp',side_effect=OSError('diagnostic')):failure(ROOT,ValueError('original'),False)
    def test_no_native_modules_loaded(self):self.assertNotIn('bpy',sys.modules);self.assertNotIn('mujoco',sys.modules)


if __name__=='__main__':
    print('Accepted source poses/meshes with CONSTRUCTED new PNG/native witnesses. NOT native Step62 rendering.',flush=True)
    result=unittest.main(argv=[sys.argv[0]]+rest,verbosity=2,exit=False)
    if not result.result.wasSuccessful():sys.exit(1)
    print('STEP62_CONTRACT_TESTS_PASS tests='+str(result.result.testsRun),flush=True)
