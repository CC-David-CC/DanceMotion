"""Recording boundary tests. Fixtures here are constructed data, NOT native physics."""
import ast
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import recorded_motion as rm
import box_stage as stage
import inspection_scene as inspector
from kinematics import make_dancer
from surface_geometry import body_capsules


def encoded(value):
    return (json.dumps(value, allow_nan=False) + '\n').encode()


def make_fixture(root):
    (root/'data/run').mkdir(parents=True)
    (root/'src').mkdir()
    inputs = {}
    for name in ('kinematics.py','body_geometry.py','surface_geometry.py','shoe_geometry.py'):
        raw = (ROOT/'src'/name).read_bytes()
        (root/'src'/name).write_bytes(raw)
        inputs['src/'+name] = rm.sha256(raw)
    source = {'stage':stage.stage_spec('single_small')}
    original = encoded(source)
    (root/'data/stage.json').write_bytes(original)
    inputs['data/stage.json'] = rm.sha256(original)
    model = b'<mujoco model="ARTIFICIAL_FIXTURE_NOT_PHYSICS"/>\n'
    (root/'data/run/model.xml').write_bytes(model)
    rows = []
    for index, z in enumerate((.971, .9696, .9698)):
        p = {'id':'physics_dancer_001','root_position':[0.,index*.00002,z],
             'local_rotations':{name:[1.,0.,0.,0.] for name in make_dancer().joints}}
        angle = index*.001
        p['local_rotations']['left_shoulder']=[math.cos(angle/2),0.,math.sin(angle/2),0.]
        rows.append({'time_seconds':index/100,'person':p})
    compressed = gzip.compress(b''.join(encoded(row) for row in rows),mtime=0)
    (root/'data/run/move_canonical.jsonl.gz').write_bytes(compressed)
    trial = {'label':'move','completed':True,'canonical_file':'move_canonical.jsonl.gz',
             'canonical_sha256':rm.sha256(compressed),'canonical_samples':len(rows),
             'initial_pelvis_z_m':.971,'duration_s':.02,
             'final_canonical_state':copy.deepcopy(rows[-1]['person']),
             'motion_verdict':{'status':'CONSTRUCTED_TEST_ONLY','passed':False}}
    report = {'schema':rm.REPORT_SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE',
              'model_file':'model.xml','model_sha256':rm.sha256(model),
              'input_sha256':inputs,'trials':[trial]}
    (root/'data/run/report.json').write_bytes(encoded(report))
    return report, rows


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.report, self.rows = make_fixture(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def compile(self):
        return rm.compile_import(self.root,'data/run/report.json','move','data/stage.json')

    def rewrite(self, rows=None):
        if rows is not None:
            raw=gzip.compress(b''.join(encoded(row) for row in rows),mtime=0)
            (self.root/'data/run/move_canonical.jsonl.gz').write_bytes(raw)
            self.report['trials'][0]['canonical_sha256']=rm.sha256(raw)
        (self.root/'data/run/report.json').write_bytes(encoded(self.report))

    def test_actual_states_timestamps_identity_and_count_exact(self):
        clip,receipt=self.compile()
        self.assertEqual(clip['fps'],100)
        self.assertEqual([f['frame'] for f in clip['frames']],[1,2,3])
        for frame,row in zip(clip['frames'],self.rows):
            self.assertEqual(frame['people'],[row['person']])
            self.assertEqual(frame['time_seconds'],row['time_seconds'])
        self.assertEqual(receipt['simulation_steps_performed'],0)
        self.assertFalse(receipt['retargeting_or_floor_repair'])

    def test_fixed_room_camera_light_spec_exact(self):
        clip,_=self.compile()
        self.assertEqual(clip['stage'],stage.stage_spec('single_small'))
        self.assertEqual(clip['frames'][0]['people'][0]['root_position'][:2],[0.,0.])
        self.assertEqual(clip['stage']['capture_rig'],stage.stage_spec()['capture_rig'])

    def test_input_files_and_objects_unchanged(self):
        before={p.relative_to(self.root):p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        clip,_=self.compile(); snapshot=copy.deepcopy(clip)
        rm.validate_recorded_clip(clip,self.root)
        self.assertEqual(clip,snapshot)
        self.assertEqual(before,{p.relative_to(self.root):p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_small_floor_penetration_retained_not_corrected(self):
        clip,_=self.compile()
        with patch.object(stage,'ROOT',self.root): result=stage.analyze_clip(clip)
        self.assertLess(result['minimum_active_surface_clearance_m'],0.)
        self.assertEqual(clip['frames'][1]['people'][0]['root_position'][2],.9696)
        self.assertGreater(result['maximum_material_anchor_drift_m'],0.)
        self.assertTrue(result['recorded_sample_match'])

    def test_render_evaluation_preserves_recorded_state(self):
        clip,_=self.compile(); person=clip['frames'][1]['people'][0]
        before=copy.deepcopy(person);rig=make_dancer()
        positions,surface=inspector.evaluate_pose(rig,body_capsules(rig),person)
        self.assertEqual(person,before)
        self.assertLess(surface['minimum_clearance'],0.)
        self.assertEqual(positions['pelvis'],tuple(person['root_position']))
        with self.assertRaises(ValueError): inspector.pose_state(rig,body_capsules(rig),person)

    def test_legacy_plan_still_rejects_penetrating_authoring(self):
        clip,_=self.compile();clip.pop('stage');clip.pop('motion')
        with self.assertRaises(ValueError): inspector.plan_scene(clip)

    def test_recording_can_preserve_completed_behavioral_failure(self):
        clip,receipt=self.compile()
        self.assertFalse(receipt['source_motion_verdict']['passed'])
        self.assertEqual(receipt['status'],'RECORDED_MOTION_SOURCE_VERIFIED')
        self.assertNotIn('physics_passed',receipt)

    def test_modified_root_rotation_timestamp_or_id_rejected(self):
        for kind in ('root','rotation','time','id','frame','fps','count'):
            clip,_=self.compile()
            if kind=='root':clip['frames'][1]['people'][0]['root_position'][2]+=.0001
            if kind=='rotation':clip['frames'][1]['people'][0]['local_rotations']['pelvis']=[1.,0.,0.,.001]
            if kind=='time':clip['frames'][1]['time_seconds']+=.001
            if kind=='id':clip['frames'][1]['people'][0]['id']='other'
            if kind=='frame':clip['frames'][1]['frame']=4
            if kind=='fps':clip['fps']=24
            if kind=='count':clip['frames'].pop()
            with self.subTest(kind=kind),self.assertRaises(ValueError):rm.validate_recorded_clip(clip,self.root)

    def test_extra_unknown_source_fields_rejected(self):
        for field in ('unknown','allow_penetration','target'):
            clip,_=self.compile();clip[field]=True
            with self.subTest(field=field),self.assertRaises(ValueError):rm.validate_recorded_clip(clip,self.root)

    def test_changed_room_lighting_or_camera_rejected(self):
        for key in ('room','lighting','camera'):
            clip,_=self.compile()
            if key=='room':clip['stage']['room']['floor_top_z_m']-=.01
            if key=='lighting':clip['stage']['lighting']['area_power_w']+=1
            if key=='camera':clip['stage']['capture_rig']['lens_mm']+=1
            with self.subTest(key=key),self.assertRaises(ValueError):rm.validate_recorded_clip(clip,self.root)

    def test_modified_dependency_rejected(self):
        (self.root/'src/kinematics.py').write_text('changed')
        with self.assertRaisesRegex(ValueError,'body changed'):self.compile()

    def test_changed_recording_and_model_hash_rejected(self):
        for filename in ('move_canonical.jsonl.gz','model.xml'):
            path=self.root/'data/run'/filename; old=path.read_bytes()
            path.write_bytes(old+b'changed')
            with self.subTest(filename=filename),self.assertRaisesRegex(ValueError,'hash mismatch'):self.compile()
            path.write_bytes(old)

    def test_report_edit_after_import_rejected(self):
        clip,_=self.compile();self.report['note']='later change';self.rewrite()
        with self.assertRaises(ValueError):rm.validate_recorded_clip(clip,self.root)

    def test_source_stage_changed_rejected(self):
        (self.root/'data/stage.json').write_bytes(encoded({'stage':stage.stage_spec()}))
        with self.assertRaisesRegex(ValueError,'hash mismatch'):self.compile()

    def test_missing_file_and_symlink_refused(self):
        path=self.root/'data/run/model.xml';old=path.read_bytes();path.unlink()
        with self.assertRaises(ValueError):self.compile()
        target=self.root/'other.xml';target.write_bytes(old);path.symlink_to(target)
        with self.assertRaises(ValueError):self.compile()

    def test_escaping_or_absolute_recording_path_refused(self):
        for bad in ('../model.xml','/tmp/model.xml','a/b','a\\b','..'):
            self.report['model_file']=bad;self.rewrite()
            with self.subTest(bad=bad),self.assertRaises(ValueError):self.compile()

    def test_duplicate_trial_and_wrong_report_type_refused(self):
        self.report['trials'].append(copy.deepcopy(self.report['trials'][0]));self.rewrite()
        with self.assertRaises(ValueError):self.compile()
        self.report['trials'].pop();self.report['schema']='target_only';self.rewrite()
        with self.assertRaises(ValueError):self.compile()

    def test_incomplete_experiment_and_trial_refused(self):
        self.report['status']='running';self.rewrite()
        with self.assertRaises(ValueError):self.compile()
        self.report['status']='MOVING_TARGET_EXPERIMENT_COMPLETE'
        self.report['trials'][0]['completed']=False;self.rewrite()
        with self.assertRaises(ValueError):self.compile()

    def test_sample_count_missing_duplicate_out_of_order_refused(self):
        for indices in ([0,2],[0,1,1],[0,2,1],[0,1,2,2]):
            self.rewrite([self.rows[i] for i in indices])
            with self.subTest(indices=indices),self.assertRaises(ValueError):self.compile()

    def test_resampling_required_is_not_silent(self):
        rows=copy.deepcopy(self.rows);rows[1]['time_seconds']=.011;self.rewrite(rows)
        with self.assertRaisesRegex(ValueError,'no automatic resampling'):self.compile()

    def test_clock_roundoff_is_measured_and_original_preserved(self):
        rows=copy.deepcopy(self.rows);rows[1]['time_seconds']+=1e-12;self.rewrite(rows)
        clip,receipt=self.compile()
        self.assertEqual(clip['frames'][1]['time_seconds'],rows[1]['time_seconds'])
        self.assertGreater(receipt['maximum_clock_roundoff_s'],0.)
        self.assertEqual(receipt['sample_span_s'],.02)

    def test_final_state_or_duration_mismatch_refused(self):
        self.report['trials'][0]['duration_s']=.03;self.rewrite()
        with self.assertRaises(ValueError):self.compile()
        self.report['trials'][0]['duration_s']=.02
        self.report['trials'][0]['final_canonical_state']['root_position'][0]=1.;self.rewrite()
        with self.assertRaises(ValueError):self.compile()

    def test_identity_discontinuity_refused(self):
        rows=copy.deepcopy(self.rows);rows[1]['person']['id']='other';self.rewrite(rows)
        with self.assertRaises(ValueError):self.compile()

    def test_missing_rotation_and_nonunit_quaternion_refused(self):
        for case in ('missing','nonunit','zero'):
            rows=copy.deepcopy(self.rows)
            if case=='missing':rows[1]['person']['local_rotations'].pop('head')
            if case=='nonunit':rows[1]['person']['local_rotations']['head']=[2.,0.,0.,0.]
            if case=='zero':rows[1]['person']['local_rotations']['head']=[0.,0.,0.,0.]
            self.rewrite(rows)
            with self.subTest(case=case),self.assertRaises(ValueError):self.compile()

    def test_quaternion_sign_kept_exact(self):
        rows=copy.deepcopy(self.rows);rows[1]['person']['local_rotations']['head']=[-1.,0.,0.,0.]
        self.rewrite(rows);clip,_=self.compile()
        self.assertEqual(clip['frames'][1]['people'][0],rows[1]['person'])

    def test_target_state_cannot_replace_actual_envelope(self):
        rows=copy.deepcopy(self.rows);rows[1]['target_person']=rows[1].pop('person');self.rewrite(rows)
        with self.assertRaises(ValueError):self.compile()

    def test_input_receipt_detects_mutation(self):
        _,receipt=self.compile()
        (self.root/'data/run/model.xml').write_bytes(b'changed')
        with self.assertRaises(ValueError):rm.recheck_inputs(self.root,receipt)

    def test_deterministic_no_shared_output_state(self):
        a,ra=self.compile();b,rb=self.compile();self.assertEqual(a,b);self.assertEqual(ra,rb)
        a['frames'][0]['people'][0]['root_position'][0]=10
        self.assertEqual(b['frames'][0]['people'][0]['root_position'][0],0.)

    def test_room_population_and_framing_still_required(self):
        clip,_=self.compile()
        for frame in clip['frames']:frame['people'][0]['root_position'][0]=7.9
        with self.assertRaises(ValueError):stage.measure_geometry(clip)


class ArchitectureTests(unittest.TestCase):
    def test_duplicate_nonfinite_json_refused(self):
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            with self.subTest(text=text),self.assertRaises(ValueError):rm.strict_json(text)

    def test_no_simulator_or_new_renderer_in_import(self):
        text=(ROOT/'src/recorded_motion.py').read_text()
        for forbidden in ('import mujoco','import bpy','mj_step(', 'mj_forward(', 'set_actor(', 'shape_key_add('):
            self.assertNotIn(forbidden,text)

    def test_shared_bake_and_readback_use_measurements_not_pose_repair(self):
        tree=ast.parse((ROOT/'src/inspection_scene.py').read_text())
        for name in ('bake_samples','verify_loaded'):
            function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
            calls=[n.func.id for n in ast.walk(function) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
            self.assertIn('evaluate_pose',calls)
            self.assertNotIn('pose_state',calls)
            if name=='verify_loaded':self.assertNotIn('set_actor',calls)
        self.assertIn('GEOMETRY_TOLERANCE_M = 1e-6',(ROOT/'src/inspection_scene.py').read_text())

    def test_authored_floor_and_anchor_contracts_retained(self):
        clip=stage.build_clip(1)
        report=stage.analyze_clip(clip)
        self.assertEqual(report['status'],'BOX_STAGE_SOURCE_VERIFIED')
        self.assertTrue(report['prescribed_sample_match'])
        clip['frames'][1]['people'][0]['root_position'][2]-=.001
        with self.assertRaises(ValueError):stage.analyze_clip(clip)

    def test_existing_output_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/'old.json';path.write_bytes(b'original')
            with self.assertRaises(FileExistsError):stage.publish_json(path,{'new':True})
            self.assertEqual(path.read_bytes(),b'original')


if __name__=='__main__':
    unittest.main(verbosity=2)
