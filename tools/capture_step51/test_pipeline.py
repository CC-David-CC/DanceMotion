"""Actual recorded inputs; CONSTRUCTED native and image witnesses where noted.

No Blender rendering or physics is performed by these tests. The fake native file
and blank PNGs exist only in isolated test directories and cannot qualify motion.
"""
from __future__ import annotations
import argparse
import ast
import copy
import gzip
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from zipfile import ZipFile
from unittest.mock import patch

parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--project',default='.')
args,remaining=parser.parse_known_args();PROJECT=Path(args.project).resolve()
sys.path.insert(0,str(PROJECT/'src'));sys.path.insert(0,str(PROJECT/'tools/capture_step40'))
import recorded_motion as rm
import capture_core as core
import capture_schedule as schedule
from common import HERE, require, strict_json, checkpoint_inputs, sha, publish, encoded, safe_path
import workflow as w


def copy_inputs(root):
    cp,_=checkpoint_inputs(PROJECT)
    files=set(json.loads((HERE/'runtime.json').read_bytes()))|{'src/recorded_motion.py','tools/capture_step40/dependencies.json'}
    files.update(cp[k] for k in ('report','canonical_file','model_file','stage_source','previous_inspection_report'))
    for rel in files:
        dest=root/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/rel,dest)
    return cp


def png_bytes():
    def chunk(kind,data):
        return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
    data=(b'\0'+bytes([80,100,120])*1280)*720
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1280,720,8,2,0,0,0))
            +chunk(b'IDAT',zlib.compress(data))+chunk(b'IEND',b''))


class RecordedInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cp,cls.hashes=checkpoint_inputs(PROJECT)
        cls.clip,cls.receipt=rm.compile_import(PROJECT,cls.cp['report'],cls.cp['trial'],cls.cp['stage_source'])
        cls.report=json.loads((PROJECT/cls.cp['report']).read_bytes())
        cls.trial=next(t for t in cls.report['trials'] if t['label']==cls.cp['trial'])
        cls.rows=rm.read_recording((PROJECT/cls.cp['canonical_file']).read_bytes(),cls.trial)[0]

    def test_all_1401_actual_samples_and_timestamps_exact(self):
        self.assertEqual(len(self.rows),1401)
        for i,(row,frame) in enumerate(zip(self.rows,self.clip['frames'])):
            self.assertEqual(frame,{'frame':i+1,'time_seconds':row['time_seconds'],'people':[row['person']]})
    def test_fourteen_second_clock_not_twelve_second_cutoff(self):
        self.assertEqual(self.clip['fps'],100);self.assertEqual(self.receipt['sample_span_s'],14.)
        self.assertEqual(self.clip['frames'][-1]['frame'],1401)
        self.assertAlmostEqual(self.clip['frames'][-1]['time_seconds'],14.,places=8)
        self.assertGreater(self.clip['frames'][1300]['time_seconds'],12.)
    def test_unrounded_timestamps_and_persistent_identity(self):
        self.assertTrue(any(f['time_seconds']!=(f['frame']-1)/100 for f in self.clip['frames'][1:]))
        self.assertEqual({r['person']['id'] for r in self.rows},{'physics_dancer_001'})
    def test_old_recording_still_reconstructs_exactly(self):
        old=json.loads((PROJECT/'data/physics_step39.json').read_bytes())
        self.assertEqual(rm.validate_recorded_clip(old,PROJECT)['samples'],1201)
    def test_source_files_not_modified(self):
        before={p:sha(PROJECT/p) for p in self.hashes}
        rm.validate_recorded_clip(self.clip,PROJECT)
        self.assertEqual(before,{p:sha(PROJECT/p) for p in self.hashes})
    def test_same_room_lighting_and_capture_rig(self):
        original=json.loads((PROJECT/self.cp['stage_source']).read_bytes())
        self.assertEqual(self.clip['stage'],original['stage'])
        old=json.loads((PROJECT/'data/physics_step39.json').read_bytes())
        self.assertEqual(self.clip['stage'],old['stage'])
    def test_zero_simulation_and_no_floor_repair(self):
        self.assertEqual(self.receipt['simulation_steps_performed'],0)
        self.assertFalse(self.receipt['retargeting_or_floor_repair'])
        from inspection_scene import evaluate_pose
        from kinematics import make_dancer
        from surface_geometry import body_capsules
        rig=make_dancer();caps=body_capsules(rig)
        clearances=[evaluate_pose(rig,caps,self.rows[i]['person'])[1]['minimum_clearance'] for i in (0,100,400,700,1400)]
        self.assertLess(min(clearances),0.,'Recorded penetration must not be concealed')
    def test_selected_recorded_pose_cannot_be_replaced_by_target(self):
        c=copy.deepcopy(self.clip);c['frames'][500]['people'][0]['root_position'][2]+=.001
        with self.assertRaises(ValueError):rm.validate_recorded_clip(c,PROJECT)
    def test_missing_late_frame_rejected(self):
        c=copy.deepcopy(self.clip);c['frames'].pop(1300)
        with self.assertRaises(ValueError):rm.validate_recorded_clip(c,PROJECT)
    def test_renumbering_or_retiming_rejected(self):
        for field,value in [('frame',1),('time_seconds',7.)]:
            c=copy.deepcopy(self.clip);c['frames'][701][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):rm.validate_recorded_clip(c,PROJECT)
    def test_relocated_camera_rejected(self):
        c=copy.deepcopy(self.clip);c['stage']['capture_rig']['cameras'][0]['location_m'][0]+=.1
        with self.assertRaises(ValueError):rm.validate_recorded_clip(c,PROJECT)
    def test_unsupported_report_schema_and_partial_trace_still_rejected(self):
        self.assertNotIn('dancemotion.target_only.v1',rm.REPORT_SCHEMAS)
        raw=gzip.compress(b'\n'.join(encoded(x).strip() for x in self.rows[:-1])+b'\n',mtime=0)
        with self.assertRaises(ValueError):rm.read_recording(raw,self.trial)
    def test_importer_has_one_decode_path_no_physics(self):
        tree=ast.parse((PROJECT/'src/recorded_motion.py').read_text())
        funcs=[n.name for n in tree.body if isinstance(n,ast.FunctionDef)]
        self.assertEqual(funcs.count('compile_import'),1);self.assertEqual(funcs.count('read_recording'),1)
        code=(PROJECT/'src/recorded_motion.py').read_text()
        self.assertNotIn('import mujoco',code);self.assertNotIn('import bpy',code)
    def test_selected_grid_and_labels_full_coverage(self):
        request=schedule.validate_request(w.make_schedule(self.clip,'a'*64))
        self.assertEqual(request['source_frames'],list(range(701,801,4)))
        selected=[self.clip['frames'][f-1] for f in request['source_frames']]
        clock=schedule.build_schedule(selected,100,25)
        self.assertEqual(clock['sample_count'],25);self.assertEqual(clock['image_count'],100)
        self.assertEqual(clock['presentation_duration_seconds'],1.);self.assertEqual(clock['nominal_sample_span_seconds'],.96)
        self.assertNotIn(801,request['source_frames'])
    def test_unselected_states_are_not_interpolated(self):
        selected=[self.clip['frames'][f-1] for f in w.FRAMES]
        times=[f['time_seconds'] for f in selected]
        clock=schedule.build_schedule(selected,100,25)
        self.assertEqual([s['source_time_seconds'] for s in clock['samples']],times)
        self.assertEqual(clock['interpolation'],'none');self.assertFalse(clock['complete_source_sequence'])
    def test_cold_binding_without_physics_or_blender(self):
        code='''import importlib.abc,sys
from pathlib import Path
class Deny(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('mujoco','bpy'):raise RuntimeError('Native import forbidden')
sys.meta_path.insert(0,Deny())
sys.path.insert(0,sys.argv[1]);import workflow
workflow.load_shared(Path(sys.argv[2]))
print('COLD_RECORDED_CAPTURE_BINDING_VERIFIED')
'''
        p=subprocess.run([sys.executable,'-I','-B','-c',code,str(HERE),str(PROJECT)],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
    def test_original_capture_and_inspector_sources_unchanged(self):
        runtime=json.loads((HERE/'runtime.json').read_bytes())
        for rel in ['src/inspection_scene.py','src/render_scene.py','src/stage_scene.py','tools/capture_step40/capture.py',
                    'tools/capture_step40/capture_core.py','tools/capture_step40/capture_schedule.py',
                    'tools/capture_step40/verify.py','tools/capture_step40/sequence_player.js']:
            self.assertEqual(sha(PROJECT/rel),runtime[rel])


class ConstructedCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(prefix='step51-constructed-native-')
        cls.root=Path(cls.tmp.name);cls.cp=copy_inputs(cls.root)
        (cls.root/'data/step51').mkdir()
        cls.clip,cls.receipt=rm.compile_import(cls.root,cls.cp['report'],cls.cp['trial'],cls.cp['stage_source'])
        publish(cls.root/w.SOURCE,cls.clip)
        cls.receipt.update(scene_file=w.SOURCE,scene_sha256=sha(cls.root/w.SOURCE),inputs_unchanged=True)
        publish(cls.root/w.IMPORT_REPORT,cls.receipt)
        publish(cls.root/w.SCHEDULE,w.make_schedule(cls.clip,sha(cls.root/w.SOURCE)))
        (cls.root/'scenes').mkdir();publish(cls.root/w.BLEND,b'CONSTRUCTED NATIVE FILE; NOT A BLENDER EXPORT')
        r=json.loads((cls.root/cls.cp['previous_inspection_report']).read_bytes())
        r.update(source_manifest=w.SOURCE,source_sha256=sha(cls.root/w.SOURCE),blend_file=w.BLEND,
                 blend_sha256=sha(cls.root/w.BLEND),source_samples=1401,person_states_checked=1401,
                 recorded_motion=copy.deepcopy(cls.receipt))
        r['geometry_audit']={**core.geometry_counts(),'max_body_transform_error_m':0.,'max_shoe_vertex_error_m':0.,'max_shoe_clearance_error_m':0.}
        r['geometry_audit']['shoe_vertices_checked']*=1401;r['geometry_audit']['body_primitives_checked']*=1401
        cls.native=r;publish(cls.root/w.INSPECTION_REPORT,r)
        cls.bundle,cls.manifest=w.verify_capture_plan(cls.root,core)
        m=cls.manifest
        m['render_settings']={'engine':'BLENDER_EEVEE','resolution':[1280,720],'percentage':100,
            'pixel_aspect':[1.,1.],'motion_blur':False,'depth_of_field':False,'border':False,'crop':False,
            'compositing':False,'sequencer':False,'multiview':False,'transparent_film':False,
            'format':'PNG','color_mode':'RGB','color_depth':'8','samples':128,'shadow_rays':4,'shadow_steps':8,
            'color_management':{'view_transform':'AgX','look':'None','exposure':0.,'gamma':1.,'display_device':'sRGB'}}
        audit={**core.geometry_counts(),'max_body_transform_error_m':0.,'max_shoe_vertex_error_m':0.,'max_shoe_clearance_error_m':0.}
        m['native_checks']={'blender_version':'5.0.1','readback_source_sha256':sha(cls.root/w.SOURCE),
            'room':{'status':'BOX_STAGE_NATIVE_VERIFIED','perspective_projection_checks':3200,
                    'room_surfaces_checked':6,'room_lights_checked':1,'maximum_projection_error_px':0.,'projection_tolerance_px':.002},
            'inputs_unchanged':True,'frame_geometry':[{'source_frame':f,'geometry':copy.deepcopy(audit)} for f in w.FRAMES]}
        (cls.root/'renders'/w.CAPTURE).mkdir(parents=True);(cls.root/'data'/w.CAPTURE).mkdir()
        raw=png_bytes()
        for frame in m['frames']:
            for camera in core.CAMERAS:
                rel=core.image_relative(w.CAPTURE,camera,frame['source_frame']);publish(cls.root/rel,raw)
                people=core.expected_image_people(frame,m['cameras'][camera]);h=core.sha_bytes(str(frame['source_frame']).encode())
                m['images'].append({'source_frame':frame['source_frame'],'time_seconds':frame['time_seconds'],
                    'camera_id':camera,'path':rel,'file':core.png_info(cls.root/rel,(1280,720)),'people':people,
                    'native_witness':{'active_camera':camera,'source_frame':frame['source_frame'],'frame_subframe':0.,
                        'camera_signature':m['cameras'][camera]['native_signature'],'scene_snapshot_before':h,
                        'scene_snapshot_after':h,'projected_joint_pixels':{p['id']:{n:j['pixel_xy'] for n,j in p['joints'].items()} for p in people}}})
        preview=core.preview_html(m);preview_rel='renders/'+w.CAPTURE+'/index.html';publish(cls.root/preview_rel,preview)
        m['preview']={'path':preview_rel,'sha256':core.sha_bytes(preview)}
        publish(cls.root/'data'/w.CAPTURE/'annotations.json',m)
        cls.initial_hashes={str(p.relative_to(cls.root)):sha(p) for p in cls.root.rglob('*') if p.is_file()}

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def reject(self,change):
        m=copy.deepcopy(self.manifest);change(m)
        with self.assertRaises((ValueError,KeyError,TypeError)):
            core.verify_annotations(self.root,m,self.bundle)

    def test_constructed_full_contract_not_native_evidence(self):
        r=core.verify_annotations(self.root,self.manifest,self.bundle)
        self.assertEqual(r['status'],'FIXED_CAMERA_SEQUENCE_VERIFIED')
        self.assertEqual((r['images'],r['image_joint_projection_checks'],r['unique_3d_joint_positions']),(100,3200,800))
        self.assertFalse(r['visibility_evaluated']);self.assertFalse(r['full_sequence_rendered'])
    def test_native_report_import_and_fixed_camera_binding(self):
        w.verify_import(self.root,self.cp,rm)
        self.assertEqual(w.verify_inspection(self.root,self.cp,self.clip),self.native)
    def test_all_label_states_match_recording(self):
        for f in self.manifest['frames']:
            original=self.clip['frames'][f['source_frame']-1]
            self.assertEqual(f['time_seconds'],original['time_seconds'])
            self.assertEqual(f['people'][0]['canonical_state'],original['people'][0])
    def test_wrong_clock_rejected(self):self.reject(lambda m:m['images'][5].update(time_seconds=7.04))
    def test_wrong_camera_source_pair_rejected(self):self.reject(lambda m:m['images'][5].update(source_frame=701))
    def test_missing_late_camera_image_rejected(self):self.reject(lambda m:m['images'].pop())
    def test_duplicate_grid_rejected(self):self.reject(lambda m:m['images'].__setitem__(5,copy.deepcopy(m['images'][4])))
    def test_reordered_grid_rejected(self):self.reject(lambda m:m['images'].reverse())
    def test_cross_camera_state_mismatch_rejected(self):
        self.reject(lambda m:m['images'][3]['native_witness'].update(scene_snapshot_before='f'*64,scene_snapshot_after='f'*64))
    def test_pose_floor_correction_rejected(self):
        self.reject(lambda m:m['frames'][2]['people'][0]['canonical_state']['root_position'].__setitem__(2,.970))
    def test_pixel_shift_rejected(self):
        self.reject(lambda m:m['images'][0]['people'][0]['joints']['pelvis']['pixel_xy'].__setitem__(0,1.))
    def test_false_visibility_rejected(self):
        self.reject(lambda m:m['semantics'].update(visibility='all_visible'))
    def test_lowered_geometry_tolerance_rejected(self):
        self.reject(lambda m:m['native_checks']['frame_geometry'][0]['geometry'].update(max_body_transform_error_m=.0000011))
    def test_fake_complete_source_claim_rejected(self):self.reject(lambda m:m.update(complete_source_sequence_rendered=True))
    def test_renderer_audit_missing_sample_rejected(self):self.reject(lambda m:m['native_checks']['frame_geometry'].pop())
    def test_verifier_read_only(self):
        core.verify_annotations(self.root,self.manifest,self.bundle)
        self.assertEqual(self.initial_hashes,{str(p.relative_to(self.root)):sha(p) for p in self.root.rglob('*') if p.is_file()})
    def test_preview_has_one_clock_original_paths_and_overlay(self):
        import re
        html=core.preview_html(self.manifest).decode()
        data=json.loads(re.search(r'<script id="sequence-data" type="application/json">(.*?)</script>',html,re.S).group(1))
        self.assertEqual(data['fps'],25);self.assertEqual(len(data['frames']),25)
        self.assertEqual(data['frames'][0]['source_frame'],701);self.assertEqual(data['frames'][-1]['source_frame'],797)
        for frame in data['frames']:
            self.assertEqual(len(frame['images']),4)
            self.assertEqual({x['source_frame'] for x in frame['images']},{frame['source_frame']})


class Safety(unittest.TestCase):
    def test_output_guards_preserve_old_files(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'data').mkdir();publish(root/'data/physics_step51.json',b'keep')
            with self.assertRaises(ValueError):w.vacant_outputs(root)
            self.assertEqual((root/'data/physics_step51.json').read_bytes(),b'keep')
    def test_paths_escape_and_symlinks(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)
            for bad in ('../x','/tmp/x','a\\b'):
                with self.assertRaises(ValueError):safe_path(r,bad)
            (r/'data').symlink_to('/tmp',target_is_directory=True)
            with self.assertRaises(ValueError):w.vacant_outputs(r)
    def test_checkpoint_hash_conflict_stops(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);cp=copy_inputs(r);(r/cp['report']).write_bytes(b'{}')
            with self.assertRaises(ValueError):checkpoint_inputs(r)
    def test_strict_json_and_create_only(self):
        for raw in ('{"a":1,"a":2}','{"x":NaN}','{"x":1e999}'):
            with self.assertRaises(ValueError):strict_json(raw)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.json';publish(p,b'keep')
            with self.assertRaises(FileExistsError):publish(p,b'bad')
    def test_no_second_renderer_or_physics_in_workflow(self):
        tree=ast.parse((HERE/'workflow.py').read_text())
        imports=[n.names[0].name for n in ast.walk(tree) if isinstance(n,ast.Import)]
        self.assertNotIn('bpy',imports);self.assertNotIn('mujoco',imports)
        code=(HERE/'workflow.py').read_text()
        for original in ('src/recorded_motion.py','src/inspection_scene.py','tools/capture_step40/capture.py','tools/capture_step40/verify.py'):
            self.assertIn(original,code)
        self.assertNotIn('frame_set(',code);self.assertNotIn('mj_step(',code)
    def test_migration_exact_two_files_and_only_importer_logic_change(self):
        m=json.loads((HERE/'migration.json').read_bytes())
        self.assertEqual(set(m['files']),{'src/recorded_motion.py','tools/capture_step40/dependencies.json'})
        old=ast.parse((HERE/'fixtures/recorded_motion_before.py').read_text())
        new=ast.parse((HERE/'payload/recorded_motion.py').read_text())
        oldf={n.name:ast.dump(n,include_attributes=False) for n in old.body if isinstance(n,ast.FunctionDef)}
        newf={n.name:ast.dump(n,include_attributes=False) for n in new.body if isinstance(n,ast.FunctionDef)}
        self.assertEqual(set(oldf),set(newf))
        self.assertEqual([name for name in oldf if oldf[name]!=newf[name]],['compile_import'])


if __name__=='__main__':
    print('Step51: actual canonical samples; constructed image/native witnesses. NOT a native export or render.',flush=True)
    unittest.main(argv=[sys.argv[0]]+remaining,verbosity=2)
