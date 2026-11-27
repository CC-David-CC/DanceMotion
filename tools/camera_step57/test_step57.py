"""Actual accepted world/camera files with constructed native witnesses and PNGs.
No native render or successful moving-view evidence is asserted by these tests.
"""
from __future__ import annotations
import argparse,ast,copy,dataclasses,hashlib,json,math,shutil,struct,sys,tempfile,unittest,zlib
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from dm57_common import *
p=argparse.ArgumentParser(add_help=False);p.add_argument('--project',default='.');args,rest=p.parse_known_args();ROOT=Path(args.project).resolve()
mods=bind(ROOT);c=mods['capture_core'];cams=mods['capture_cameras'];io=mods['dm55_io']

def png():
    def chunk(k,b):return struct.pack('>I',len(b))+k+b+struct.pack('>I',zlib.crc32(k+b)&0xffffffff)
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1280,720,8,2,0,0,0))+chunk(b'IDAT',zlib.compress((b'\0'+bytes([42,72,95])*1280)*720))+chunk(b'IEND',b'')

def base_bundle(root=ROOT):
    report=strict(safe(root,REPORT).read_bytes());clip=strict(safe(root,report['source_manifest']).read_bytes())
    base=strict(safe(root,BASE).read_bytes())
    from inspection_scene import plan_scene
    b={'root':root,'report':report,'report_relative':REPORT,'clip':clip,'selected':[clip['frames'][f-1] for f in FRAMES],
       'source_relative':report['source_manifest'],'blend_relative':report['blend_file'],'plan':plan_scene(clip),
       'recording':{},'schedule_file':None,'lighting_request_file':None,'capture_lighting':None,
       'input_sha256':{REPORT:sha(safe(root,REPORT)),report['source_manifest']:sha(safe(root,report['source_manifest'])),BASE:sha(safe(root,BASE))}}
    b['camera_request_file']=REQUEST;b['camera_request']=cams.validate_request(make_request(root),b)
    b['capture_schedule']=c.build_schedule(b['selected'],100,camera_order=[CAMERA])
    return b,base

class Trajectory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.b,cls.base=base_bundle();cls.req=cls.b['camera_request'];cls.row=cls.req['added_cameras'][0]
    def change(self,fn):
        v=copy.deepcopy(self.req);fn(v)
        with self.assertRaises((ValueError,KeyError,TypeError)):cams.validate_request(v,self.b)
    def test_knots_exact(self):
        for k in self.row['trajectory']['knots']:self.assertEqual(cams.location_at(self.row['trajectory'],k['time_seconds']),k['location_m'])
    def test_stationary_intervals(self):
        t=self.row['trajectory'];ks=t['knots']
        for a,b in [ks[:2],ks[2:]]:
            self.assertEqual(cams.location_at(t,(a['time_seconds']+b['time_seconds'])/2),a['location_m'])
    def test_midpoint(self):
        t=self.row['trajectory'];ks=t['knots'];self.assertAlmostEqual(cams.location_at(t,(ks[1]['time_seconds']+ks[2]['time_seconds'])/2)[0],3.7)
    def test_single_knot_is_constant(self):
        t=copy.deepcopy(self.row['trajectory']);t['knots']=t['knots'][:1]
        self.assertEqual(cams.location_at(t,50),[4.,-4.,2.2])
    def test_no_endpoint_clamp(self):
        for t in [0,14]:
            with self.assertRaises(ValueError):cams.location_at(self.row['trajectory'],t)
    def test_nonfinite_time(self):
        for t in [True,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):cams.location_at(self.row['trajectory'],t)
    def test_c2_join_numeric(self):
        t=self.row['trajectory'];eps=1e-4
        for k in t['knots'][1:3]:
            s=k['time_seconds'];x=cams.location_at(t,s)[0];l=cams.location_at(t,s-eps)[0];r=cams.location_at(t,s+eps)[0]
            self.assertLess(abs((r-l)/(2*eps)),1e-5);self.assertLess(abs((r-2*x+l)/eps**2),.02)
    def test_proper_camera_basis(self):
        for f in self.base['frames']:c.calibration(cams.ideal_signature(self.row,f['time_seconds']))
    def test_projection_matches_independent_pinhole(self):
        from box_stage import project
        for f in self.base['frames']:
            cs,opt=cams.spec_at(self.b,f,CAMERA);cal=c.calibration(cams.ideal_signature(self.row,f['time_seconds']))
            for p in f['people']:
                for xyz in p['joints_world_m'].values():self.assertLess(math.dist(c.project(xyz,cal)['pixel_xy'],project(xyz,cs,opt)[:2]),1e-10)
    def test_actual_world_framed_all_25(self):
        fs=[self.b['clip']['frames'][f['source_sample_index']] for f in self.base['frames']]
        result=cams.sampled_clearance(self.b,fs);self.assertEqual(result['samples'],25);self.assertGreater(result['minimum_camera_center_clearance_m'],.2)
    def test_constant_existing_camera_signatures(self):
        for f in self.base['frames']:
            for n in c.CAMERAS:self.assertEqual(cams.planned_signature(self.b,f,n),self.b['report']['fixed_cameras'][n])
    def test_fixed_time_signature_same_lookup(self):
        self.assertEqual(cams.camera_at(self.base,701,'room_SE'),self.base['cameras']['room_SE'])
    def test_request_owns_metadata(self):
        v=copy.deepcopy(self.req);r=cams.validate_request(v,self.b);v['added_cameras'][0]['optics']['lens']=999;self.assertNotEqual(v,r)
    def test_unknown_field(self):self.change(lambda r:r.update(ignore_camera_motion=True))
    def test_existing_camera_cannot_be_replaced(self):self.change(lambda r:r['added_cameras'][0].update(id='room_NE'))
    def test_inspector_cannot_be_capture(self):self.change(lambda r:r['added_cameras'][0].update(id='inspection_camera'))
    def test_duplicate_id(self):self.change(lambda r:r['added_cameras'].append(copy.deepcopy(r['added_cameras'][0])))
    def test_foreign_source(self):self.change(lambda r:r.update(source_sha256='0'*64))
    def test_wrong_receipt(self):self.change(lambda r:r.update(inspection_report_sha256='0'*64))
    def test_out_of_order_knots(self):self.change(lambda r:r['added_cameras'][0]['trajectory']['knots'].reverse())
    def test_boolean_knot(self):self.change(lambda r:r['added_cameras'][0]['trajectory']['knots'][0].update(time_seconds=True))
    def test_nan_position(self):self.change(lambda r:r['added_cameras'][0]['trajectory']['knots'][0].update(location_m=[float('nan'),0,1]))
    def test_singular_look_at(self):self.change(lambda r:r['added_cameras'][0]['trajectory'].update(target_m=[4,-4,2.2]))
    def test_scaled_sample_rejected(self):
        a=cams.ideal_signature(self.row,7.48);b=copy.deepcopy(a);b['matrix_world'][0][0]*=2
        with self.assertRaises(ValueError):cams.check_signature(b,a)
    def test_camera_drift_rejected(self):
        a=cams.ideal_signature(self.row,7.48);b=copy.deepcopy(a);b['matrix_world'][0][3]+=.001
        with self.assertRaises(ValueError):cams.check_signature(b,a)
    def test_camera_clip_change_rejected(self):
        a=cams.ideal_signature(self.row,7.48);b=copy.deepcopy(a);b['clip'][0]=1
        with self.assertRaises(ValueError):cams.check_signature(b,a)
    def test_resolution_change(self):self.change(lambda r:r['added_cameras'][0]['optics'].update(resolution=[100,100]))
    def test_nonpositive_focal(self):self.change(lambda r:r['added_cameras'][0]['optics'].update(lens=0))
    def test_trajectory_does_not_read_actor_state(self):
        src=(Path(cams.__file__)).read_text();tree=ast.parse(src);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='location_at')
        self.assertNotIn('people',ast.unparse(fn))

class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='dm57-contract-');cls.root=Path(cls.temp.name)
        cp=strict((HERE/'checkpoint.json').read_bytes())['files']
        for rel in cp:
            p=cls.root/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,p)
        cls.b,cls.base=base_bundle(cls.root);b=cls.b
        (cls.root/WORK).mkdir(parents=True)
        publish(cls.root/REQUEST,make_request(cls.root));b['input_sha256'][REQUEST]=sha(cls.root/REQUEST)
        cls.m=c.dataset_header(b,CAPTURE);m=cls.m
        m['render_settings']=copy.deepcopy(cls.base['render_settings'])
        geom={k:(v*2) for k,v in c.geometry_counts().items()};geom.update(max_body_transform_error_m=0.,max_shoe_vertex_error_m=0.,max_shoe_clearance_error_m=0.)
        m['native_checks']={'blender_version':'5.0.1','readback_source_sha256':b['report']['source_sha256'],
            'room':{'status':'BOX_STAGE_NATIVE_VERIFIED','perspective_projection_checks':768,'room_surfaces_checked':6,
                    'room_lights_checked':1,'maximum_projection_error_px':0.,'projection_tolerance_px':.002},
            'frame_geometry':[{'source_frame':f,'geometry':copy.deepcopy(geom)} for f in FRAMES],'inputs_unchanged':True}
        names=list(c.CAMERAS)+['inspection_camera','Room.Light01']+['constructed_mesh_'+str(i) for i in range(144)]
        sigs=copy.deepcopy(b['report']['fixed_cameras']);sigs['inspection_camera']=copy.deepcopy(sigs['room_SE'])
        baseline={i['source_frame']:i['native_witness']['scene_snapshot_before'] for i in cls.base['images']}
        records=[]
        for f in cls.base['frames']:
            samples={CAMERA:c.calibration(cams.planned_signature(b,f,CAMERA))}
            snap={'frame':f['source_frame'],'subframe':0.,'sha256':baseline[f['source_frame']], 'objects':149,
                  'evaluated_mesh_vertices':1234,'cameras':copy.deepcopy(sigs)}
            records.append({'source_frame':f['source_frame'],'time_seconds':f['time_seconds'],'original_snapshot':snap,
                            'sampled_cameras':samples,'geometry':copy.deepcopy(geom),'materials':{'sha256':'f'*64,'materials':6}})
        m['native_checks']['camera_addition']={'schema':'dancemotion.camera_addition_native.v1','original_object_names':names,
                 'added_camera_names':[CAMERA],'samples':records,'native_scene_saved':False}
        image_dir=cls.root/'renders'/CAPTURE;image_dir.mkdir(parents=True);(cls.root/'data'/CAPTURE).mkdir(parents=True)
        for frame in m['frames']:
            row=next(x for x in records if x['source_frame']==frame['source_frame']);cal=row['sampled_cameras'][CAMERA]
            m['camera_samples'][str(frame['source_frame'])]={CAMERA:copy.deepcopy(cal)}
            rel=c.image_relative(CAPTURE,CAMERA,frame['source_frame'],camera_order=[CAMERA]);(cls.root/rel).write_bytes(png())
            pixels={p['id']:{j:c.project(xyz,cal)['pixel_xy'] for j,xyz in p['joints_world_m'].items()} for p in frame['people']}
            m['images'].append({'source_frame':frame['source_frame'],'time_seconds':frame['time_seconds'],'camera_id':CAMERA,
                'path':rel,'file':c.png_info(cls.root/rel,[1280,720]),'people':c.expected_image_people(frame,cal),
                'native_witness':{'active_camera':CAMERA,'source_frame':frame['source_frame'],'frame_subframe':0.,
                'camera_signature':cal['native_signature'],'scene_snapshot_before':'e'*64,'scene_snapshot_after':'e'*64,
                'projected_joint_pixels':pixels,'original_snapshot_before':row['original_snapshot'],'original_snapshot_after':row['original_snapshot'],
                'materials_before':row['materials'],'materials_after':row['materials']}})
        raw=c.preview_html(m);publish(image_dir/'index.html',raw);m['preview']={'path':f'renders/{CAPTURE}/index.html','sha256':digest(raw)}
        publish(cls.root/f'data/{CAPTURE}/annotations.json',m)
        result=c.verify_annotations(cls.root,m,b);result['annotations_sha256']=sha(cls.root/f'data/{CAPTURE}/annotations.json')
        publish(cls.root/f'data/{CAPTURE}/report.json',result)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def mutate(self,fn):
        m=copy.deepcopy(self.m);fn(m)
        with self.assertRaises((ValueError,KeyError,TypeError)):c.verify_annotations(self.root,m,self.b)
    def test_constructed_complete_contract_not_render_claim(self):
        r=c.verify_annotations(self.root,self.m,self.b);self.assertEqual(r['image_joint_projection_checks'],192);self.assertEqual(r['images'],3)
    def test_missing_camera_sample(self):self.mutate(lambda m:m['camera_samples'].pop('749'))
    def test_wrong_sampled_pose(self):self.mutate(lambda m:m['camera_samples']['749'][CAMERA]['native_signature']['matrix_world'][0].__setitem__(3,5))
    def test_false_static_calibration(self):self.mutate(lambda m:m.update(cameras=self.base['cameras']))
    def test_one_camera_used_at_all_times(self):self.mutate(lambda m:m['camera_samples'].__setitem__('749',copy.deepcopy(m['camera_samples']['701'])))
    def test_original_scene_changed(self):self.mutate(lambda m:m['images'][0]['native_witness']['original_snapshot_after'].update(sha256='0'*64))
    def test_fixed_camera_changed(self):self.mutate(lambda m:m['native_checks']['camera_addition']['samples'][0]['original_snapshot']['cameras']['room_NE'].update(lens=21))
    def test_material_mutation(self):self.mutate(lambda m:m['images'][0]['native_witness']['materials_after'].update(sha256='0'*64))
    def test_wrong_source_time(self):self.mutate(lambda m:m['frames'][0].update(time_seconds=7.0))
    def test_floor_snap_rejected(self):self.mutate(lambda m:m['frames'][0]['people'][0]['canonical_state']['root_position'].__setitem__(2,1.))
    def test_camera_outside_trajectory_audit(self):self.mutate(lambda m:m['native_checks']['camera_addition']['samples'].pop())
    def test_camera_render_time_mismatch(self):self.mutate(lambda m:m['images'][1]['native_witness'].update(source_frame=701))
    def test_wrong_projection(self):self.mutate(lambda m:m['images'][0]['people'][0]['joints']['pelvis']['pixel_xy'].__setitem__(0,0))
    def test_native_projection_drift(self):self.mutate(lambda m:m['images'][0]['native_witness']['projected_joint_pixels']['dancer_001']['pelvis'].__setitem__(0,0))
    def test_changed_exposure(self):self.mutate(lambda m:m['render_settings']['color_management'].update(exposure=1.))
    def test_native_save_rejected(self):self.mutate(lambda m:m.update(native_scene_saved=True))
    def test_geometry_count_missing(self):self.mutate(lambda m:m['native_checks']['frame_geometry'][0]['geometry'].update(shoe_vertices_checked=1))
    def test_tolerance_unchanged(self):self.assertEqual((c.GEOMETRY_TOLERANCE_M,c.PROJECTION_TOLERANCE_PX),(1e-6,.002))
    def test_immutable_source_and_split_lineage(self):
        from dm57_index import build,check_catalog
        cat=build(self.root,mods);r=check_catalog(cat,self.root,mods)
        self.assertEqual((r['observations'],r['streams'],r['synchronous_subsets']),(15,5,93))
    def test_camera_truth_outside_sensor_input(self):
        from dm57_index import build
        cat=build(self.root,mods);store=io.Store(self.root,cat.assets)
        for x in cat.inputs(store,list(cat.by_id)):
            self.assertEqual(set(dataclasses.asdict(x)),{'observation_token','stream_token','timestamp_s','width','height','png_bytes'})
    def test_surface_truth_not_borrowed(self):
        from dm57_index import build
        cat=build(self.root,mods)
        for v in cat.supervision['views'].values():self.assertEqual(v['surface_measurement_status'],'not_measured');self.assertIsNone(v['surface_queries_ref'])
    def test_rendered_camera_samples_three_refs_one_identity(self):
        from dm57_index import build
        cat=build(self.root,mods);rows=[r for oid,r in cat.by_id.items() if cat.supervised(oid)['view']['source_camera_id']==CAMERA]
        self.assertEqual(len({r['stream_id'] for r in rows}),1)
        self.assertEqual(len(rows),3)
    def test_full_new_binding_checks_native_file_and_request(self):
        # Explicit fake native bytes in a separate path, never called a Blender result.
        for rel in c.strict_json((Path(c.__file__).parent/'dependencies.json').read_bytes()):
            dest=self.root/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():shutil.copyfile(ROOT/rel,dest)
        report=copy.deepcopy(self.b['report']);native=self.root/'scenes/constructed_binding.blend';native.parent.mkdir(exist_ok=True)
        native.write_bytes(b'CONSTRUCTED TEST NATIVE BYTES; NOT BLENDER')
        report['blend_file']='scenes/constructed_binding.blend';report['blend_sha256']=sha(native)
        report_rel='data/constructed_binding_report.json';(self.root/report_rel).write_bytes(c.json_bytes(report))
        baseline=copy.deepcopy(self.base);baseline['inspection_report']=report_rel
        baseline_rel='data/constructed_baseline.json';(self.root/baseline_rel).write_bytes(c.json_bytes(baseline))
        req=copy.deepcopy(self.b['camera_request']);req.update(inspection_report=report_rel,inspection_report_sha256=sha(self.root/report_rel),
                 baseline_annotations=baseline_rel,baseline_annotations_sha256=sha(self.root/baseline_rel))
        reqrel='data/constructed_request.json';(self.root/reqrel).write_bytes(c.json_bytes(req))
        bound=c.bind_inputs(self.root,report_rel,FRAMES,camera_request_file=reqrel)
        self.assertEqual(bound['capture_schedule']['image_count'],3)
        self.assertEqual(cams.order(bound),[CAMERA])
        before=native.read_bytes();native.write_bytes(b'corrupt')
        try:
            with self.assertRaises(ValueError):c.bind_inputs(self.root,report_rel,FRAMES,camera_request_file=reqrel)
        finally:native.write_bytes(before)

    def test_review_contains_real_image_paths(self):
        from dm57_index import build
        from dm57_review import render
        cat=build(self.root,mods);raw=render(cat,self.root,mods)
        self.assertIn(b'camera_mobile_001',raw);self.assertIn(b'not a video',raw)
        self.assertNotIn(b'visible: true',raw)

class NativeBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.b,_=base_bundle()
    def make_native(self):
        frame=self.b['selected'][1]
        wanted=cams.planned_signature(self.b,frame,CAMERA)
        obj=SimpleNamespace(name=CAMERA,animation_data=None,constraints=[],parent=None,matrix_world=None,
                            data=SimpleNamespace(animation_data=None,dof=SimpleNamespace(use_dof=False)))
        scene=SimpleNamespace(frame_current=frame['frame'],frame_subframe=0.,objects={CAMERA:obj})
        bpy=SimpleNamespace(context=SimpleNamespace(scene=scene,view_layer=SimpleNamespace(update=lambda:None)))
        def signature(o,size):return {**copy.deepcopy(wanted),'matrix_world':copy.deepcopy(o.matrix_world)}
        return frame,obj,scene,bpy,signature
    def test_capture_dispatches_camera_not_lighting_preparer(self):
        # Execute the actual shared entry up to the preparation boundary with
        # an explicit artificial bpy. No native render is claimed.
        import capture, inspection_scene, stage_scene, capture_lighting
        from contextlib import ExitStack
        class ReachedCamera(Exception): pass
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);b=copy.deepcopy(self.b);b['root']=root
            native=root/b['blend_relative'];native.parent.mkdir(parents=True);native.write_bytes(b'CONSTRUCTED')
            objects=[SimpleNamespace(name=n,type='CAMERA') for n in list(c.CAMERAS)+['inspection_camera']]
            scene=SimpleNamespace(objects=objects)
            bpy=SimpleNamespace(app=SimpleNamespace(version=(5,0,1),version_string='5.0.1'),
                context=SimpleNamespace(scene=scene),ops=SimpleNamespace(wm=SimpleNamespace(open_mainfile=lambda **kw:None)))
            args=SimpleNamespace(project=str(root),frames=','.join(map(str,FRAMES)),inspection_report=REPORT,
                output_name=CAPTURE,schedule=None,lighting_request=None,camera_request=REQUEST)
            with ExitStack() as st:
                st.enter_context(patch.dict(sys.modules,{'bpy':bpy}))
                st.enter_context(patch.object(c,'bind_inputs',return_value=b))
                st.enter_context(patch.object(inspection_scene,'read_saved_inspection_metadata',return_value=b['report']['fixed_cameras']))
                st.enter_context(patch.object(stage_scene,'verify_stage_loaded',return_value={}))
                st.enter_context(patch.object(capture,'configure_render',return_value={}))
                st.enter_context(patch.object(capture,'observe_render_settings',return_value={}))
                camera=st.enter_context(patch.object(cams,'prepare_native',side_effect=ReachedCamera))
                lighting=st.enter_context(patch.object(capture_lighting,'prepare_native',side_effect=AssertionError('Wrong native preparer')))
                with self.assertRaises(ReachedCamera):capture.run(args)
                camera.assert_called_once();lighting.assert_not_called()
            self.assertFalse((root/'data'/CAPTURE).exists())

    def test_only_added_camera_matrix_changes(self):
        f,obj,scene,bpy,signature=self.make_native();original=copy.deepcopy(f)
        with patch.dict(sys.modules,{'mathutils':SimpleNamespace(Matrix=lambda m:copy.deepcopy(m))}),patch('inspection_scene.signature',signature):
            row=cams.sample_native(bpy,self.b,f,[1280,720])
        self.assertEqual(f,original);self.assertEqual(scene.frame_current,f['frame']);self.assertEqual(list(row),[CAMERA])
        self.assertEqual(obj.matrix_world,cams.planned_signature(self.b,f,CAMERA)['matrix_world'])
    def test_native_subframe_rejected(self):
        f,obj,scene,bpy,signature=self.make_native();scene.frame_subframe=.5
        with patch.dict(sys.modules,{'mathutils':SimpleNamespace(Matrix=lambda m:m)}),patch('inspection_scene.signature',signature):
            with self.assertRaises(ValueError):cams.sample_native(bpy,self.b,f,[1280,720])
        self.assertIsNone(obj.matrix_world)
    def test_native_constraint_rejected(self):
        f,obj,scene,bpy,signature=self.make_native();obj.constraints=['track actor']
        with patch.dict(sys.modules,{'mathutils':SimpleNamespace(Matrix=lambda m:m)}),patch('inspection_scene.signature',signature):
            with self.assertRaises(ValueError):cams.sample_native(bpy,self.b,f,[1280,720])
    def test_native_animated_optics_rejected(self):
        f,obj,scene,bpy,signature=self.make_native();obj.data.animation_data=object()
        with patch.dict(sys.modules,{'mathutils':SimpleNamespace(Matrix=lambda m:m)}),patch('inspection_scene.signature',signature):
            with self.assertRaises(ValueError):cams.sample_native(bpy,self.b,f,[1280,720])
    def test_snapshot_inventory_is_read_only(self):
        from lighting_study import nonlighting_snapshot
        matrix=[[float(i==j) for j in range(4)] for i in range(4)]
        objects=[]
        for name in ['retained','added']:
            obj=SimpleNamespace(name=name,type='EMPTY',hide_render=False,matrix_world=matrix)
            obj.evaluated_get=lambda g,o=obj:o;objects.append(obj)
        scene=SimpleNamespace(objects=objects,frame_current=701,frame_subframe=0.)
        bpy=SimpleNamespace(context=SimpleNamespace(evaluated_depsgraph_get=lambda:object()))
        a=nonlighting_snapshot(bpy,scene,[1280,720]);b=nonlighting_snapshot(bpy,scene,[1280,720],object_names=['retained','added'])
        self.assertEqual(a,b)
        d=nonlighting_snapshot(bpy,scene,[1280,720],object_names=['retained']);self.assertEqual(d['objects'],1)
        self.assertEqual([o.name for o in scene.objects],['retained','added'])
        with self.assertRaises(ValueError):nonlighting_snapshot(bpy,scene,[1280,720],object_names=['missing'])
    def test_native_unexpected_pose_not_repaired(self):
        f,obj,scene,bpy,signature=self.make_native()
        def corrupt(o,size):
            v=signature(o,size);v['matrix_world'][0][3]+=.01;return v
        with patch.dict(sys.modules,{'mathutils':SimpleNamespace(Matrix=lambda m:copy.deepcopy(m))}),patch('inspection_scene.signature',corrupt):
            with self.assertRaises(ValueError):cams.sample_native(bpy,self.b,f,[1280,720])

class Files(unittest.TestCase):
    def test_finite_json(self):
        for x in ['{"x":1,"x":2}','{"x":NaN}','{"x":1e999}']:
            with self.assertRaises(ValueError):strict(x)
    def test_path_escape(self):
        for s in ['../file','/tmp/file','data/../file','data//file']:
            with self.assertRaises(ValueError):safe(ROOT,s,False)
    def test_source_no_physics_or_scene_save(self):
        src=Path(cams.__file__).read_text();self.assertNotIn('save_as_mainfile',src);self.assertNotIn('mj_step',src)
    def test_one_native_render_call(self):
        src=(Path(c.__file__).parent/'capture.py').read_text();self.assertEqual(src.count('bpy.ops.render.render('),1)
        for p in HERE.glob('dm57_*.py'):self.assertNotIn('bpy.ops.render.render(',p.read_text())
    def test_output_guard(self):
        from dm57_workflow import guard
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/WORK).mkdir(parents=True)
            with self.assertRaises(ValueError):guard(root)
    def test_added_camera_cannot_be_image_path_in_old_profile(self):
        with self.assertRaises(ValueError):c.image_relative('test',CAMERA,701)
    def test_shared_reader_unchanged(self):
        cp=strict((HERE/'checkpoint.json').read_bytes())['files']
        for rel,h in cp.items():
            if rel.startswith(('tools/observations_step55/','tools/observations_step56/')):self.assertEqual(sha(ROOT/rel),h)
    def test_no_bpy_loaded(self):self.assertNotIn('bpy',sys.modules)
    def test_new_sources_compile(self):
        for p in HERE.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')

if __name__=='__main__':
    print('Actual accepted world and labels; CONSTRUCTED new camera/native/PNG witnesses. Not native moving-camera evidence.',flush=True)
    result=unittest.main(argv=[sys.argv[0],*rest],verbosity=2,exit=False).result
    if not result.wasSuccessful():raise SystemExit(1)
    print(f'STEP57_CONTRACT_TESTS_PASS tests={result.testsRun}',flush=True)
