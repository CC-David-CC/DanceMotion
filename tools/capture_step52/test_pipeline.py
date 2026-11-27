"""Actual source states; CONSTRUCTED .blend/PNG/native witnesses, not render evidence."""
import argparse
import ast
import copy
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import zlib

p=argparse.ArgumentParser(add_help=False);p.add_argument('--project',default='.')
a,rest=p.parse_known_args();PROJECT=Path(a.project).resolve();HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(PROJECT/'src'),str(PROJECT/'tools/capture_step40')]
import recorded_motion as rm
import capture_core as core
import capture_schedule as sch
import workflow as w
from common import CHANGED,RECEIPT,checkpoint_inputs,strict_json,encoded,publish,sha,digest,safe_path


def copy_inputs(root):
    cp,inputs=checkpoint_inputs(PROJECT)
    files=set(json.loads((HERE/'runtime.json').read_text()))|set(CHANGED)|set(inputs)
    for rel in files:
        dest=root/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,dest)
    (root/RECEIPT).write_bytes(encoded({'status':'CONSTRUCTED_INSTALL_RECEIPT_FOR_TEST_ONLY'}))
    return cp,inputs


def blank_png():
    def chunk(k,d):return struct.pack('>I',len(d))+k+d+struct.pack('>I',zlib.crc32(k+d)&0xffffffff)
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1280,720,8,2,0,0,0))+chunk(b'IDAT',zlib.compress((b'\0'+b'\0'*3840)*720))+chunk(b'IEND',b'')


def scene_fixture(root,count=2,name='fixture52'):
    cp,inputs=copy_inputs(root);n=w.names(name);(root/n['work']).mkdir()
    request=json.loads((HERE/f'examples/instances_{count:02d}.json').read_text())
    (root/n['request']).write_bytes(encoded(request));(root/n['work']/'plan.json').write_bytes(encoded({'constructed':True}))
    clip,receipt=rm.compile_instances(root,request)
    (root/n['source']).write_bytes(encoded(clip))
    from box_stage import measure_geometry
    imported={**receipt,'instance_request':n['request'],'instance_request_sha256':sha(root/n['request']),
              'scene_file':n['source'],'scene_sha256':sha(root/n['source']),
              'geometry_measurements':measure_geometry(clip),'inputs_unchanged':True}
    (root/n['import']).write_bytes(encoded(imported))
    (root/n['blend']).parent.mkdir(exist_ok=True);(root/n['blend']).write_bytes(b'CONSTRUCTED TEST BYTES. NOT A BLENDER FILE.')
    report=strict_json((root/cp['inspection_report']).read_bytes())
    report.update(source_manifest=n['source'],source_sha256=sha(root/n['source']),blend_file=n['blend'],blend_sha256=sha(root/n['blend']),
                  person_count=count,person_states_checked=count*1401,recorded_motion=receipt)
    report['geometry_audit']={k:v*count*1401 for k,v in core.geometry_counts().items()}
    report['geometry_audit'].update(max_body_transform_error_m=0.,max_shoe_vertex_error_m=0.,max_shoe_clearance_error_m=0.)
    report['box_stage']['native_checks']['perspective_projection_checks']=count*1401*32*4
    (root/n['inspection']).write_bytes(encoded(report))
    return cp,inputs,n,clip,receipt,report


def make_capture(root,n,mode):
    if mode=='sequence':
        request={'schema':sch.REQUEST_SCHEMA,'source_manifest':n['source'],'source_sha256':sha(root/n['source']),
                 'source_fps':100,'source_frames':list(w.SEQUENCE_FRAMES),'presentation_fps':25,'camera_order':list(core.CAMERAS)}
        (root/n['schedule']).write_bytes(encoded(request))
    bundle=w.capture_plan(root,n,mode,core);m=core.dataset_header(bundle,n[mode]);count=len(bundle['plan']['ids'])
    m['render_settings']={'engine':'BLENDER_EEVEE','resolution':[1280,720],'percentage':100,'pixel_aspect':[1.,1.],
        'motion_blur':False,'depth_of_field':False,'border':False,'crop':False,'compositing':False,'sequencer':False,
        'multiview':False,'transparent_film':False,'format':'PNG','color_mode':'RGB','color_depth':'8',
        'samples':128,'shadow_rays':4,'shadow_steps':8,'color_management':{'view_transform':'AgX','look':'None','exposure':0.,'gamma':1.,'display_device':'sRGB'}}
    geom={k:v*count for k,v in core.geometry_counts().items()}
    geom.update(max_body_transform_error_m=0.,max_shoe_vertex_error_m=0.,max_shoe_clearance_error_m=0.)
    m['native_checks']={'blender_version':'5.0.1','readback_source_sha256':sha(root/n['source']),
        'room':{'status':'BOX_STAGE_NATIVE_VERIFIED','perspective_projection_checks':len(m['frames'])*count*32*4,
                'room_surfaces_checked':6,'room_lights_checked':1,'maximum_projection_error_px':0.,'projection_tolerance_px':.002},
        'inputs_unchanged':True,'frame_geometry':[{'source_frame':f['source_frame'],'geometry':copy.deepcopy(geom)} for f in m['frames']]}
    (root/'renders'/n[mode]).mkdir(parents=True);(root/'data'/n[mode]).mkdir()
    raw=blank_png()
    from box_stage import project
    rig=bundle['clip']['stage']['capture_rig']
    for f in m['frames']:
        for camera in core.CAMERAS:
            rel=core.image_relative(n[mode],camera,f['source_frame']);(root/rel).write_bytes(raw)
            cam=next(v for v in rig['cameras'] if v['id']==camera)
            pixels={p['id']:{j:list(project(x,cam,rig)[:2]) for j,x in p['joints_world_m'].items()} for p in f['people']}
            m['images'].append({'source_frame':f['source_frame'],'camera_id':camera,'time_seconds':f['time_seconds'],
                'path':rel,'file':core.png_info(root/rel,(1280,720)),'people':core.expected_image_people(f,m['cameras'][camera]),
                'native_witness':{'active_camera':camera,'source_frame':f['source_frame'],'frame_subframe':0.,
                'camera_signature':m['cameras'][camera]['native_signature'],'scene_snapshot_before':'a'*64,
                'scene_snapshot_after':'a'*64,'projected_joint_pixels':pixels}})
    preview=core.preview_html(m);rel='renders/'+n[mode]+'/index.html';(root/rel).write_bytes(preview)
    m['preview']={'path':rel,'sha256':digest(preview)}
    (root/'data'/n[mode]/'annotations.json').write_bytes(encoded(m))
    r=core.verify_annotations(root,m,bundle)
    r.update(annotations_sha256=sha(root/'data'/n[mode]/'annotations.json'))
    (root/'data'/n[mode]/'report.json').write_bytes(encoded(r))
    return bundle,m,r


class CaptureContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(prefix='step52_constructed_');cls.root=Path(cls.tmp.name)
        cls.cp,cls.inputs,cls.n,cls.clip,cls.receipt,cls.native=scene_fixture(cls.root)
        cls.bundle,cls.m,cls.report=make_capture(cls.root,cls.n,'smoke')
        cls.sb,cls.sm,cls.sr=make_capture(cls.root,cls.n,'sequence')
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def reject(self,fn,sequence=False):
        m=copy.deepcopy(self.sm if sequence else self.m);fn(m)
        with self.assertRaises((ValueError,KeyError,TypeError)):core.verify_annotations(self.root,m,self.sb if sequence else self.bundle)

    def test_two_person_smoke_counts(self):
        self.assertEqual((self.report['images'],self.report['people'],self.report['unique_3d_joint_positions'],self.report['image_joint_projection_checks']),(12,2,192,768))
    def test_sequence_counts_same_camera_images_two_people(self):
        self.assertEqual((self.sr['images'],self.sr['people'],self.sr['unique_3d_joint_positions'],self.sr['image_joint_projection_checks']),(100,2,1600,6400))
        self.assertEqual(self.sr['capture_schedule']['presentation_duration_seconds'],1.)
    def test_every_camera_has_both_original_instances(self):
        for image in self.sm['images']:self.assertEqual([p['id'] for p in image['people']],['dancer_001','dancer_002'])
    def test_each_frame_refers_to_correct_recording_and_time(self):
        entries={e['id']:e for e in self.sm['recording_instances']['instances']}
        for frame in self.sm['frames']:
            for person in frame['people']:
                e=entries[person['id']];p=person['recording_sample']
                self.assertEqual(p,{'recording_id':e['recording_id'],'source_person_id':'physics_dancer_001',
                                   'source_sample_index':frame['source_frame']-1,'source_time_seconds':frame['time_seconds']})
    def test_source_mapping_swap_rejected(self):
        def edit(m):m['recording_instances']['instances'][0]['recording_id']=m['recording_instances']['instances'][1]['recording_id']
        self.reject(edit)
    def test_missing_source_registry_rejected(self):self.reject(lambda m:m.pop('recording_instances'))
    def test_changed_source_sample_index_rejected(self):self.reject(lambda m:m['frames'][0]['people'][1]['recording_sample'].update(source_sample_index=0))
    def test_changed_source_time_rejected(self):self.reject(lambda m:m['frames'][1]['people'][0]['recording_sample'].update(source_time_seconds=7.5))
    def test_changed_source_person_id_rejected(self):self.reject(lambda m:m['frames'][1]['people'][0]['recording_sample'].update(source_person_id='renamed'))
    def test_swapped_person_pixel_sets_rejected(self):
        def edit(m):
            p=m['images'][0]['people'];p[0]['joints'],p[1]['joints']=p[1]['joints'],p[0]['joints']
        self.reject(edit)
    def test_duplicate_person_in_image_rejected(self):self.reject(lambda m:m['images'][0]['people'].__setitem__(1,copy.deepcopy(m['images'][0]['people'][0])))
    def test_missing_person_in_one_view_rejected(self):self.reject(lambda m:m['images'][2]['people'].pop())
    def test_one_actor_removed_from_frame_rejected(self):self.reject(lambda m:m['frames'][1]['people'].pop())
    def test_identity_changes_halfway_rejected(self):self.reject(lambda m:m['images'][48]['people'][1].update(id='dancer_003'),True)
    def test_native_geometry_counts_must_include_both(self):self.reject(lambda m:m['native_checks']['frame_geometry'][1]['geometry'].__setitem__('body_primitives_checked',67))
    def test_native_projection_counts_must_include_both(self):self.reject(lambda m:m['native_checks']['room'].update(perspective_projection_checks=384))
    def test_native_projection_of_second_actor_corruption_rejected(self):self.reject(lambda m:m['images'][0]['native_witness']['projected_joint_pixels']['dancer_002']['head'].__setitem__(0,10.))
    def test_missing_camera_image_rejected(self):self.reject(lambda m:m['images'].pop())
    def test_wrong_shared_snapshot_rejected(self):self.reject(lambda m:m['images'][1]['native_witness'].update(scene_snapshot_before='b'*64,scene_snapshot_after='b'*64))
    def test_camera_pose_refit_rejected(self):self.reject(lambda m:m['cameras']['room_NE']['native_signature']['matrix_world'][0].__setitem__(3,8.))
    def test_visibility_cannot_be_claimed(self):self.reject(lambda m:m['semantics'].update(visibility='both_visible'))
    def test_lowered_geometry_or_projection_limits_rejected(self):
        self.reject(lambda m:m['native_checks']['frame_geometry'][0]['geometry'].update(max_body_transform_error_m=.0000011))
        self.reject(lambda m:m['native_checks']['room'].update(projection_tolerance_px=.01))
    def test_labels_are_world_placed_not_source_origin(self):
        f=self.m['frames'][0];ys=[p['joints_world_m']['pelvis'][1] for p in f['people']]
        self.assertGreater(ys[1]-ys[0],2.3)
    def test_source_pose_or_root_repair_rejected(self):self.reject(lambda m:m['frames'][0]['people'][1]['canonical_state']['root_position'].__setitem__(2,1.))
    def test_one_clock_and_scene_ids_in_sequence_viewer(self):
        text=core.preview_html(self.sm).decode()
        data=json.loads(re.search(r'<script id="sequence-data" type="application/json">(.*?)</script>',text,re.S).group(1))
        self.assertEqual(len(data['frames']),25);self.assertEqual(len(data['recording_instances']['instances']),2)
        self.assertIn('ctx.fillText(person.id',text)
        for f in data['frames']:
            self.assertEqual(len({i['time_seconds'] for i in f['images']}),1)
    def test_still_overlays_include_both_scene_ids(self):
        text=core.preview_html(self.m).decode()
        self.assertIn('dancer_001</text>',text);self.assertIn('dancer_002</text>',text)
    def test_raw_png_is_unmarked_fixture_and_never_mutated_by_preview(self):
        before={i['path']:sha(self.root/i['path']) for i in self.m['images']};core.preview_html(self.m)
        self.assertEqual(before,{i['path']:sha(self.root/i['path']) for i in self.m['images']})
    def test_native_readback_source_and_full_population(self):
        self.assertEqual(w.inspect_result(self.root,self.n,self.clip,self.receipt,self.cp,core),self.native)
    def test_import_matches_all_recorded_states(self):
        c,r,_=w.verify_source(self.root,self.n,rm);self.assertEqual(c,self.clip);self.assertEqual(r,self.receipt)
    def test_native_incomplete_person_count_rejected(self):
        path=self.root/self.n['inspection'];old=path.read_bytes();r=json.loads(old);r['person_states_checked']=1401
        try:
            path.write_bytes(encoded(r))
            with self.assertRaises(ValueError):core.bind_inputs(self.root,self.n['inspection'],w.SMOKE_FRAMES)
        finally:path.write_bytes(old)
    def test_complete_smoke_return_preserves_original_source_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);shutil.copytree(self.root,root,dirs_exist_ok=True)
            out=w.package_result(root,self.n,'smoke',self.cp,self.inputs,core,self.clip,self.receipt,self.native)
            self.assertEqual(out['status'],'RECORDED_INSTANCES_SMOKE_VERIFIED');self.assertFalse(out['coupled_dynamics'])
            with ZipFile(root/f'data/{self.n["name"]}_smoke_return.zip') as z:
                m=json.loads(z.read('return_manifest.json'))
                self.assertTrue(all(digest(z.read(k))==v for k,v in m['files'].items()))
                self.assertIn('data/mujoco_step50/whole_right_1000hz_canonical.jsonl.gz',z.namelist())
            with self.assertRaises(FileExistsError):w.package_result(root,self.n,'smoke',self.cp,self.inputs,core,self.clip,self.receipt,self.native)
    def test_complete_sequence_return_requires_same_source_and_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);shutil.copytree(self.root,root,dirs_exist_ok=True)
            w.package_result(root,self.n,'smoke',self.cp,self.inputs,core,self.clip,self.receipt,self.native)
            out=w.package_result(root,self.n,'sequence',self.cp,self.inputs,core,self.clip,self.receipt,self.native)
            self.assertEqual((out['images'],out['joint_projections']),(100,6400))
    def test_changed_image_stops_return(self):
        path=self.root/self.m['images'][0]['path'];old=path.read_bytes()
        try:
            path.write_bytes(old+b'corrupt')
            with self.assertRaises(ValueError):w.package_result(self.root,self.n,'smoke',self.cp,self.inputs,core,self.clip,self.receipt,self.native)
        finally:path.write_bytes(old)
    def test_changed_capture_report_stops_return(self):
        path=self.root/'data'/self.n['smoke']/'report.json';old=path.read_bytes();r=json.loads(old);r['people']=1
        try:
            path.write_bytes(encoded(r))
            with self.assertRaises(ValueError):w.package_result(self.root,self.n,'smoke',self.cp,self.inputs,core,self.clip,self.receipt,self.native)
        finally:path.write_bytes(old)
    def test_standalone_unchanged_verifier(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);shutil.copytree(self.root,root,dirs_exist_ok=True)
            (root/'data'/self.n['smoke']/'report.json').unlink()
            r=subprocess.run([sys.executable,'-B',str(root/'tools/capture_step40/verify.py'),'--project',str(root),'--output-name',self.n['smoke']],capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr);self.assertIn('Joint projections: 768',r.stdout)


class TenPersonCapture(unittest.TestCase):
    def test_same_capture_contract_at_ten_people(self):
        with tempfile.TemporaryDirectory(prefix='step52_ten_constructed_') as d:
            root=Path(d);cp,inputs,n,clip,receipt,native=scene_fixture(root,10,'fixture_ten')
            bundle,m,r=make_capture(root,n,'smoke')
            self.assertEqual((r['images'],r['people'],r['unique_3d_joint_positions'],r['image_joint_projection_checks']),(12,10,960,3840))
            self.assertEqual(len(m['recording_instances']['recordings']),2)
            self.assertEqual(len(m['recording_instances']['instances']),10)
            w.inspect_result(root,n,clip,receipt,cp,core)


class WorkflowArchitecture(unittest.TestCase):
    def test_no_second_exporter_integrator_or_renderer(self):
        text=(HERE/'workflow.py').read_text();self.assertNotIn('bpy.ops',text);self.assertNotIn('mj_step',text)
        self.assertIn('src/inspection_scene.py',text);self.assertIn('tools/capture_step40/capture.py',text)
    def test_dependency_manifest_matches_six_declared_changes(self):
        m=json.loads((HERE/'migration.json').read_text());self.assertEqual(set(m['files']),set(CHANGED))
        self.assertNotIn('src/inspection_scene.py',CHANGED);self.assertNotIn('src/render_scene.py',CHANGED)
        self.assertNotIn('tools/capture_step40/capture.py',CHANGED)
    def test_symlink_and_escape_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'link').symlink_to('/tmp',target_is_directory=True)
            for path in ('link/a','../a','/tmp/a'):
                with self.assertRaises(ValueError):safe_path(root,path)
    def test_names_and_publication_are_create_only(self):
        for name in ('../bad','','/abs'):
            with self.assertRaises(ValueError):w.names(name)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'keep';publish(p,b'a')
            with self.assertRaises(FileExistsError):publish(p,b'b')
            self.assertEqual(p.read_bytes(),b'a')
    def test_scene_and_schedule_do_not_change_image_count_per_person(self):
        self.assertEqual((len(w.SMOKE_FRAMES)*4,len(w.SEQUENCE_FRAMES)*4),(12,100))

if __name__=='__main__':
    print('Constructed .blend witnesses and blank PNGs with ACTUAL recorded states; NOT native evidence.',flush=True)
    unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
