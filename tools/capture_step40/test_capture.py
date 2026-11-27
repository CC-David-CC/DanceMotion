"""Contract tests with original source data and CONSTRUCTED native/image witnesses.
These tests do not execute Blender and must never be called rendering evidence.
"""
from __future__ import annotations
import argparse
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile
import zlib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import capture_core as c
parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--project',default='.')
args,remaining=parser.parse_known_args();PROJECT=Path(args.project).resolve()
sys.path.insert(0,str(PROJECT/'src'))


def png_bytes(w=1280,h=720):
    def chunk(kind,data):return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
    row=b'\x00'+bytes([80,100,120])*w
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))
            +chunk(b'IDAT',zlib.compress(row*h))+chunk(b'IEND',b''))


def tree_hashes(root):
    return {str(p.relative_to(root)):c.sha_file(p) for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='dancemotion-capture-contract-')
        cls.root=Path(cls.temp.name)
        source=c.strict_json((PROJECT/'data/physics_step39.json').read_bytes())
        motion=source['motion']
        dependencies=c.strict_json((HERE/'dependencies.json').read_bytes())
        files=list(dependencies)+['data/physics_step39.json','data/physics_step39_inspection_report.json',
             motion['source_report'],motion['canonical_file'],motion['physics_model_file'],motion['stage_source']]
        for relative in set(files):
            p=cls.root/relative;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/relative,p)
        # Deliberately fake native file, referenced only by this isolated fixture.
        blend=cls.root/'scenes/physics_step39_inspection.blend';blend.parent.mkdir();blend.write_bytes(b'CONSTRUCTED TEST BYTES, NOT BLENDER')
        report=c.strict_json((cls.root/'data/physics_step39_inspection_report.json').read_bytes())
        report['blend_sha256']=c.sha_file(blend)
        cls.report_rel='data/fixture_inspection_report.json'
        (cls.root/cls.report_rel).write_bytes(c.json_bytes(report))
        cls.bundle=c.bind_inputs(cls.root,cls.report_rel,c.DEFAULT_FRAMES)
        cls.manifest=c.dataset_header(cls.bundle,'capture_fixture')
        m=cls.manifest
        m['render_settings']={'engine':'BLENDER_EEVEE','resolution':[1280,720],'percentage':100,
            'pixel_aspect':[1.,1.],'motion_blur':False,'depth_of_field':False,'border':False,'crop':False,
            'compositing':False,'sequencer':False,'multiview':False,'transparent_film':False,
            'format':'PNG','color_mode':'RGB','color_depth':'8','samples':128,'shadow_rays':4,'shadow_steps':8,
            'color_management':{'view_transform':'AgX','look':'None','exposure':0.,'gamma':1.,'display_device':'sRGB'}}
        geom={**c.geometry_counts(),'max_body_transform_error_m':0.,'max_shoe_vertex_error_m':0.,'max_shoe_clearance_error_m':0.}
        m['native_checks']={'blender_version':report['blender_version'],
            'readback_source_sha256':report['source_sha256'],
            'room':{'status':'BOX_STAGE_NATIVE_VERIFIED','perspective_projection_checks':384,
                    'room_surfaces_checked':6,'room_lights_checked':1,
                    'maximum_projection_error_px':0.,'projection_tolerance_px':.002},
            'inputs_unchanged':True,
            'frame_geometry':[{'source_frame':f,'geometry':copy.deepcopy(geom)} for f in c.DEFAULT_FRAMES]}
        (cls.root/'renders/capture_fixture').mkdir(parents=True)
        (cls.root/'data/capture_fixture').mkdir()
        from box_stage import project
        rig=source['stage']['capture_rig']
        for frame in m['frames']:
            for cam in c.CAMERAS:
                rel=c.image_relative('capture_fixture',cam,frame['source_frame'])
                (cls.root/rel).write_bytes(png_bytes())
                cs=next(x for x in rig['cameras'] if x['id']==cam)
                pixels={p['id']:{j:list(project(xyz,cs,rig)[:2]) for j,xyz in p['joints_world_m'].items()} for p in frame['people']}
                m['images'].append({'source_frame':frame['source_frame'],'camera_id':cam,
                    'time_seconds':frame['time_seconds'],'path':rel,'file':c.png_info(cls.root/rel,(1280,720)),
                    'people':c.expected_image_people(frame,m['cameras'][cam]),
                    'native_witness':{'active_camera':cam,'source_frame':frame['source_frame'],'frame_subframe':0.,
                        'camera_signature':m['cameras'][cam]['native_signature'],
                        'scene_snapshot_before':'a'*64,'scene_snapshot_after':'a'*64,'projected_joint_pixels':pixels}})
        preview=c.preview_html(m);(cls.root/'renders/capture_fixture/index.html').write_bytes(preview)
        m['preview']={'path':'renders/capture_fixture/index.html','sha256':c.sha_bytes(preview)}
        cls.initial=tree_hashes(cls.root)

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def mutated(self,change):
        m=copy.deepcopy(self.manifest);change(m)
        with self.assertRaises((ValueError,KeyError,TypeError)):c.verify_annotations(self.root,m,self.bundle)

    def test_constructed_complete_contract_not_render_evidence(self):
        r=c.verify_annotations(self.root,self.manifest,self.bundle)
        self.assertEqual(r['images'],12);self.assertEqual(r['image_joint_projection_checks'],384)
        self.assertFalse(r['visibility_evaluated']);self.assertFalse(r['full_sequence_rendered'])
        self.assertLess(r['maximum_ideal_rig_projection_error_px'],.002)

    def test_exact_original_time_and_state_retained(self):
        for truth,source in zip(self.manifest['frames'],self.bundle['selected']):
            self.assertEqual(truth['time_seconds'],source['time_seconds'])
            self.assertEqual(truth['people'][0]['canonical_state'],source['people'][0])
        self.assertEqual([x['nominal_time_seconds'] for x in self.manifest['frames']],[3.,5.5,11.])

    def test_sparse_frames_cannot_be_renumbered(self):
        self.mutated(lambda m:m['frames'][0].update(source_frame=1))

    def test_exact_timestamp_not_replaced_by_nominal_time(self):
        self.mutated(lambda m:m['images'][0].update(time_seconds=3.))

    def test_source_world_joint_shift_rejected(self):
        self.mutated(lambda m:m['frames'][0]['people'][0]['joints_world_m']['pelvis'].__setitem__(0,.001))

    def test_pelvis_floor_repair_rejected(self):
        self.mutated(lambda m:m['frames'][0]['people'][0]['canonical_state']['root_position'].__setitem__(2,1.))

    def test_identity_change_rejected(self):
        self.mutated(lambda m:m['images'][0]['people'][0].update(id='other_person'))

    def test_inspector_cannot_be_recording_camera(self):
        self.mutated(lambda m:m['images'][0].update(camera_id='inspection_camera'))

    def test_calibration_moved_camera_rejected(self):
        self.mutated(lambda m:m['cameras']['room_NE']['native_signature']['matrix_world'][0].__setitem__(3,8.))

    def test_intrinsics_change_rejected(self):
        self.mutated(lambda m:m['cameras']['room_NE']['K'][0].__setitem__(0,800.))

    def test_missing_camera_time_image_rejected(self):
        self.mutated(lambda m:m['images'].pop())

    def test_duplicate_camera_time_image_rejected(self):
        self.mutated(lambda m:m['images'].__setitem__(1,copy.deepcopy(m['images'][0])))

    def test_missing_joint_rejected(self):
        self.mutated(lambda m:m['images'][0]['people'][0]['joints'].pop('head'))

    def test_flipped_pixel_y_rejected(self):
        def change(m):
            xy=m['images'][0]['people'][0]['joints']['head']['pixel_xy'];xy[1]=720-xy[1]
        self.mutated(change)

    def test_half_pixel_coordinate_shift_rejected(self):
        def change(m):m['images'][0]['people'][0]['joints']['head']['pixel_xy'][0]+=.5
        self.mutated(change)

    def test_native_projection_drift_rejected(self):
        def change(m):m['images'][0]['native_witness']['projected_joint_pixels']['physics_dancer_001']['head'][0]+=.1
        self.mutated(change)

    def test_nonfinite_native_projection_rejected(self):
        def change(m):m['images'][0]['native_witness']['projected_joint_pixels']['physics_dancer_001']['head'][0]=math.nan
        self.mutated(change)

    def test_native_wrong_camera_rejected(self):
        self.mutated(lambda m:m['images'][0]['native_witness'].update(active_camera='room_NW'))

    def test_native_subframe_rejected(self):
        self.mutated(lambda m:m['images'][0]['native_witness'].update(frame_subframe=.5))

    def test_geometry_mutation_during_render_rejected(self):
        self.mutated(lambda m:m['images'][0]['native_witness'].update(scene_snapshot_after='b'*64))

    def test_native_room_failure_cannot_claim_pass(self):
        self.mutated(lambda m:m['native_checks']['room'].update(maximum_projection_error_px=.01))

    def test_derived_float_roundoff_has_separate_tiny_tolerance(self):
        m=copy.deepcopy(self.manifest)
        m['frames'][0]['people'][0]['joints_world_m']['pelvis'][0]+=1e-12
        m['images'][0]['people'][0]['joints']['head']['pixel_xy'][0]+=1e-10
        c.verify_annotations(self.root,m,self.bundle)

    def test_native_geometry_tolerance_not_relaxed(self):
        self.mutated(lambda m:m['native_checks']['frame_geometry'][0]['geometry'].update(max_body_transform_error_m=1.01e-6))

    def test_missing_native_geometry_coverage_rejected(self):
        self.mutated(lambda m:m['native_checks']['frame_geometry'][0]['geometry'].update(shoe_vertices_checked=1))

    def test_visibility_not_invented(self):
        self.mutated(lambda m:m['semantics'].update(visibility='all_visible'))
        self.mutated(lambda m:m['images'][0]['people'][0]['joints']['head'].update(visible=True))

    def test_full_sequence_claim_rejected(self):
        self.mutated(lambda m:m.update(complete_source_sequence_rendered=True))

    def test_blur_crop_and_compositor_rejected(self):
        for key in ['motion_blur','border','crop','compositing','sequencer','multiview','depth_of_field']:
            with self.subTest(key=key):self.mutated(lambda m:m['render_settings'].__setitem__(key,True))

    def test_bad_image_digest_rejected(self):
        self.mutated(lambda m:m['images'][0]['file'].update(sha256='0'*64))

    def test_cross_camera_image_path_swap_rejected(self):
        self.mutated(lambda m:m['images'][0].update(path=m['images'][1]['path']))

    def test_projection_verification_leaves_inputs_unchanged(self):
        before=tree_hashes(self.root);c.verify_annotations(self.root,self.manifest,self.bundle)
        self.assertEqual(before,tree_hashes(self.root))

    def test_changed_source_rejected_and_restored(self):
        path=self.root/'data/physics_step39.json';raw=path.read_bytes()
        try:
            path.write_bytes(raw+b'\n')
            with self.assertRaises(ValueError):c.bind_inputs(self.root,self.report_rel,c.DEFAULT_FRAMES)
        finally:path.write_bytes(raw)

    def test_modified_native_file_rejected_and_restored(self):
        path=self.root/'scenes/physics_step39_inspection.blend';raw=path.read_bytes()
        try:
            path.write_bytes(raw+b'changed')
            with self.assertRaises(ValueError):c.bind_inputs(self.root,self.report_rel,c.DEFAULT_FRAMES)
        finally:path.write_bytes(raw)

    def test_preview_separate_from_raw_images(self):
        before={i['path']:c.sha_file(self.root/i['path']) for i in self.manifest['images']}
        data=c.preview_html(self.manifest).decode()
        self.assertEqual(data.count('<img '),12);self.assertEqual(data.count('<svg '),12)
        self.assertNotIn('http',data);self.assertIn('not detected or visible landmarks',data)
        self.assertEqual(before,{i['path']:c.sha_file(self.root/i['path']) for i in self.manifest['images']})

    def test_standalone_verifier_bundle_constructed_fixture(self):
        # Executed on an isolated, explicitly constructed image/native fixture.
        path=self.root/'data/capture_fixture/annotations.json';path.write_bytes(c.json_bytes(self.manifest))
        try:
            proc=subprocess.run([sys.executable,'-B',str(HERE/'verify.py'),'--project',str(self.root),
                                 '--output-name','capture_fixture','--bundle'],capture_output=True,text=True,timeout=40)
            self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
            archive=self.root/'data/capture_fixture_return.zip'
            with ZipFile(archive) as z:
                self.assertEqual(len(z.namelist()),15);self.assertIsNone(z.testzip())
            proc2=subprocess.run([sys.executable,'-B',str(HERE/'verify.py'),'--project',str(self.root),
                                 '--output-name','capture_fixture'],capture_output=True,text=True,timeout=40)
            self.assertNotEqual(proc2.returncode,0);self.assertIn('Report exists',proc2.stdout)
        finally:
            for rel in ['data/capture_fixture/annotations.json','data/capture_fixture/report.json','data/capture_fixture_return.zip']:
                (self.root/rel).unlink(missing_ok=True)


class MathsAndFiles(unittest.TestCase):
    def identity_signature(self):
        return dict(type='PERSP',sensor_fit='HORIZONTAL',shift=[0.,0.],resolution=[1280,720],
                    lens=20.,sensor_width=36.,sensor_height=20.25,clip=[.05,100.],ortho_scale=6.,
                    matrix_world=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]])

    def test_center_axis_and_top_left_y(self):
        camera=c.calibration(self.identity_signature());f=1280*20/36
        self.assertEqual(c.project([0,0,-5],camera)['pixel_xy'],[640.,360.])
        self.assertAlmostEqual(c.project([1,0,-5],camera)['pixel_xy'][0],640+f/5)
        self.assertAlmostEqual(c.project([0,1,-5],camera)['pixel_xy'][1],360-f/5)

    def test_translated_camera(self):
        s=self.identity_signature();s['matrix_world'][0][3]=12
        self.assertEqual(c.project([12,0,-5],c.calibration(s))['pixel_xy'],[640.,360.])

    def test_behind_and_focal_plane_rejected(self):
        camera=c.calibration(self.identity_signature())
        for p in [[0,0,5],[0,0,0]]:
            with self.assertRaises(ValueError):c.project(p,camera)

    def test_in_frame_and_clip_are_not_visibility(self):
        camera=c.calibration(self.identity_signature())
        self.assertFalse(c.project([0,0,-.01],camera)['within_clip'])
        self.assertFalse(c.project([100,0,-5],camera)['in_image'])
        self.assertNotIn('visible',c.project([0,0,-5],camera))

    def test_scaled_mirrored_and_singular_cameras_rejected(self):
        for value in [0.,2.,-1.]:
            s=self.identity_signature();s['matrix_world'][0][0]=value
            with self.assertRaises(ValueError):c.calibration(s)

    def test_projection_scope_not_extended_silently(self):
        for key,value in [('type','ORTHO'),('sensor_fit','VERTICAL'),('shift',[.1,0.])]:
            s=self.identity_signature();s[key]=value
            with self.assertRaises(ValueError):c.calibration(s)

    def test_duplicate_and_nonfinite_json(self):
        for raw in ['{"a":1,"a":2}','{"a":NaN}','{"a":1e999}']:
            with self.assertRaises(ValueError):c.strict_json(raw)

    def test_frame_selection(self):
        self.assertEqual(c.parse_frames('301,551,1101'),c.DEFAULT_FRAMES)
        for value in ['301,301,1101','551,301,1101','1,2','0,1,2','1,2,3,4','a,2,3']:
            with self.assertRaises(ValueError):c.parse_frames(value)

    def test_safe_names(self):
        for name in ['../x','/tmp/x','a/b','a\\b','.','..','']:
            with self.assertRaises(ValueError):c.output_name(name)

    def test_safe_path_and_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'a').mkdir();(root/'a/x').write_bytes(b'x');(root/'alias').symlink_to(root/'a',target_is_directory=True)
            self.assertEqual(c.safe_path(root,'a/x'),root/'a/x')
            for rel in ['../x','/etc/passwd','alias/x']:
                with self.assertRaises(ValueError):c.safe_path(root,rel)

    def test_create_only_publication(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x';c.publish(p,{'hello':'world'});before=p.read_bytes()
            with self.assertRaises(FileExistsError):c.publish(p,{'hello':'bad'})
            self.assertEqual(p.read_bytes(),before)

    def test_png_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.png';p.write_bytes(png_bytes(16,9));self.assertEqual(c.png_info(p,(16,9))['height'],9)
            original=p.read_bytes()
            for data in [original[:-3],original+b'junk',original[:55]+bytes([original[55]^1])+original[56:]]:
                p.write_bytes(data)
                with self.assertRaises(ValueError):c.png_info(p,(16,9))

    def test_png_resolution_not_inferred_from_label(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.png';p.write_bytes(png_bytes(16,9))
            with self.assertRaises(ValueError):c.png_info(p,(1280,720))

    def test_native_path_no_scene_mutation_or_simulation_calls(self):
        tree=ast.parse((HERE/'capture.py').read_text())
        names={n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id for n in ast.walk(tree)
               if isinstance(n,ast.Call) and isinstance(n.func,(ast.Attribute,ast.Name))}
        self.assertFalse(names & {'set_actor','bake_samples','build_scene','save_as_mainfile','mj_step','apply_lighting'})
        self.assertIn('audit_actor',names);self.assertIn('verify_stage_loaded',names)

    def test_package_sources_compile_and_no_installer(self):
        for p in HERE.glob('*.py'):compile(p.read_text(),str(p),'exec')
        shell=(HERE/'run.sh').read_text()
        self.assertNotIn('pip ',shell);self.assertNotIn('uv ',shell)
        self.assertNotIn('install.py',shell);self.assertIn('--disable-autoexec',shell)


if __name__=='__main__':
    print('Constructed PNG/native witnesses; original recorded source math. NOT native Blender evidence.',flush=True)
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():print('STEP40_CONTRACT_TESTS_PASS',flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
