"""Actual-recording source tests; no Blender, physics or rendered-image evidence."""
import argparse
import ast
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

p=argparse.ArgumentParser(add_help=False);p.add_argument('--project',default='.')
a,rest=p.parse_known_args();ROOT=Path(a.project).resolve();HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import recorded_motion as rm
import box_stage as bs
from kinematics import make_dancer


def request(count=2):return json.loads((HERE/f'examples/instances_{count:02d}.json').read_text())

def state_map(clip,index):return {p['id']:p for p in clip['frames'][index]['people']}


class RealRecordings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request=request();cls.clip,cls.receipt=rm.compile_instances(ROOT,cls.request)
        cls.sources={label:rm.compile_import(ROOT,'data/mujoco_step50/report.json',label,'data/phrase_step33.json')[0]
                     for label in ('whole_left_1000hz','whole_right_1000hz')}
        cls.prior=json.loads((ROOT/'data/physics_step51.json').read_text())

    def test_all_2802_states_exact_except_declared_id_and_xy(self):
        for i,frame in enumerate(self.clip['frames']):
            for person,entry in zip(frame['people'],self.request['instances']):
                original=self.sources[entry['trial']]['frames'][i]
                self.assertEqual(frame['time_seconds'],original['time_seconds'])
                self.assertEqual(person['local_rotations'],original['people'][0]['local_rotations'])
                self.assertEqual(person['root_position'][2],original['people'][0]['root_position'][2])
                self.assertEqual(person,rm.place_person(original['people'][0],entry))

    def test_two_different_source_recordings_not_a_mirrored_copy(self):
        m=self.clip['motion'];self.assertEqual(len(m['recordings']),2)
        self.assertEqual(len({x['canonical_sha256'] for x in m['recordings'].values()}),2)
        self.assertNotEqual(self.sources['whole_left_1000hz']['frames'][350]['people'],
                            self.sources['whole_right_1000hz']['frames'][350]['people'])

    def test_scene_identity_distinct_from_source_identity(self):
        inst=self.clip['motion']['instances']
        self.assertEqual([x['id'] for x in inst],['dancer_001','dancer_002'])
        self.assertEqual({x['source_person_id'] for x in inst},{'physics_dancer_001'})

    def test_singleton_history_reconstructs_exactly(self):
        self.assertEqual(self.sources['whole_left_1000hz'],self.prior)
        old=json.loads((ROOT/'data/physics_step39.json').read_text())
        m=old['motion'];new,_=rm.compile_import(ROOT,m['source_report'],m['trial'],m['stage_source'])
        self.assertEqual(new,old)

    def test_complete_fourteen_second_clock(self):
        self.assertEqual(len(self.clip['frames']),1401);self.assertEqual(self.clip['fps'],100)
        self.assertEqual(self.clip['frames'][0]['frame'],1);self.assertEqual(self.clip['frames'][-1]['frame'],1401)
        self.assertEqual(self.receipt['sample_span_s'],14.)
        self.assertNotEqual(self.clip['frames'][700]['time_seconds'],7.0)

    def test_original_room_lighting_and_cameras_unchanged(self):
        self.assertEqual(self.clip['stage'],self.prior['stage'])
        self.assertEqual(bs.digest(self.clip['stage']['capture_rig']), '26fe11edda4d9ffdf1d4ff0a7579eb55296ffef91ffdbedc56a3e84a62544ca3')

    def test_one_through_ten_preserve_existing_instances(self):
        reference=None
        for count in range(1,11):
            clip,rec=rm.compile_instances(ROOT,request(count))
            self.assertEqual(rec['person_count'],count)
            self.assertEqual(rec['person_states_checked'],count*1401)
            if reference:
                for i,f in enumerate(reference['frames']):
                    self.assertEqual(clip['frames'][i]['people'][:-1],f['people'])
                self.assertEqual(clip['motion']['instances'][:-1],reference['motion']['instances'])
            reference=clip
        self.assertEqual(rec['unique_recording_count'],2)
        # A 10-person conservative separation/framing audit also covers every
        # unchanged subset above. No native scene or human motion is inferred.
        geometry=bs.measure_geometry(reference)
        self.assertGreaterEqual(geometry['minimum_actor_box_gap_m'],.2)
        self.assertGreater(min(geometry['minimum_normalized_camera_margin'].values()),.05)

    def test_reorder_and_remove_do_not_move_or_rename(self):
        req=copy.deepcopy(self.request);req['instances'].reverse();c,_=rm.compile_instances(ROOT,req)
        for i in range(1401):self.assertEqual(state_map(c,i),state_map(self.clip,i))
        req['instances']=req['instances'][:1];c,_=rm.compile_instances(ROOT,req)
        for i in range(1401):self.assertEqual(c['frames'][i]['people'][0],self.clip['frames'][i]['people'][1])
        self.assertEqual(c['motion']['instances'][0],self.clip['motion']['instances'][1])

    def test_reusing_a_source_does_not_share_mutable_person_objects(self):
        c,_=rm.compile_instances(ROOT,request(3))
        first=copy.deepcopy(c['frames'][0]['people'][0]);later=copy.deepcopy(c['frames'][1]['people'][2])
        c['frames'][0]['people'][2]['local_rotations']['head'][0]=.5
        self.assertEqual(c['frames'][0]['people'][0],first);self.assertEqual(c['frames'][1]['people'][2],later)

    def test_input_request_is_not_mutated(self):
        req=copy.deepcopy(self.request);before=copy.deepcopy(req);rm.compile_instances(ROOT,req);self.assertEqual(req,before)

    def test_source_files_are_read_only(self):
        before={p:rm.sha256((ROOT/p).read_bytes()) for p in self.receipt['input_sha256']}
        rm.validate_recorded_clip(self.clip,ROOT)
        after={p:rm.sha256((ROOT/p).read_bytes()) for p in before};self.assertEqual(before,after)

    def test_fk_translation_applies_to_all_joints_without_changing_height(self):
        rig=make_dancer()
        for i in (0,200,400,750,1100,1400):
            for person,e in zip(self.clip['frames'][i]['people'],self.request['instances']):
                orig=self.sources[e['trial']]['frames'][i]['people'][0]
                xyz,q=rig.forward(person['local_rotations'],person['root_position']);old,_=rig.forward(orig['local_rotations'],orig['root_position'])
                for joint,v in xyz.items():
                    self.assertLess(math.dist(v,[old[joint][0]+e['translation_xy_m'][0],old[joint][1]+e['translation_xy_m'][1],old[joint][2]]),1e-12)

    def test_original_soft_clearance_is_not_repaired(self):
        g=bs.measure_geometry(self.clip)
        self.assertLess(g['minimum_active_surface_clearance_m'],0.)
        self.assertAlmostEqual(g['minimum_active_surface_clearance_m'],-.0005571996769550142,places=14)
        self.assertGreater(g['minimum_actor_box_gap_m'],1.9)

    def test_every_expanded_sample_revalidated(self):
        self.assertEqual(rm.validate_recorded_clip(self.clip,ROOT),self.receipt)
        for idx in (0,700,1400):
            c=copy.deepcopy(self.clip);c['frames'][idx]['people'][1]['root_position'][0]+=.001
            with self.assertRaises(ValueError):rm.validate_recorded_clip(c,ROOT)

    def test_mutating_a_rotation_identity_or_clock_rejected(self):
        edits=[lambda c:c['frames'][100]['people'][1]['local_rotations']['head'].__setitem__(0,.9),
               lambda c:c['frames'][100]['people'][1].update(id='other'),
               lambda c:c['frames'][700].update(time_seconds=7.),
               lambda c:c['frames'].pop(),
               lambda c:c['frames'][50]['people'].reverse()]
        for fn in edits:
            c=copy.deepcopy(self.clip);fn(c)
            with self.assertRaises(ValueError):rm.validate_recorded_clip(c,ROOT)

    def test_changed_provenance_is_rejected_even_if_pose_unchanged(self):
        for field in ('source_person_id','recording_id'):
            c=copy.deepcopy(self.clip);c['motion']['instances'][0][field]='changed'
            with self.assertRaises(ValueError):rm.validate_recorded_clip(c,ROOT)
        c=copy.deepcopy(self.clip);rid=next(iter(c['motion']['recordings']))
        c['motion']['recordings'][rid]['canonical_sha256']='0'*64
        with self.assertRaises(ValueError):rm.validate_recorded_clip(c,ROOT)

    def test_overlap_is_rejected_by_shared_geometry_not_relocated(self):
        req=copy.deepcopy(self.request);req['instances'][1]['translation_xy_m']=req['instances'][0]['translation_xy_m'][:]
        c,_=rm.compile_instances(ROOT,req)
        with self.assertRaisesRegex(ValueError,'overlap|separation'):bs.measure_geometry(c)

    def test_outside_camera_or_room_is_rejected_not_refit(self):
        req=copy.deepcopy(self.request);req['instances'][1]['translation_xy_m']=[20.,0.]
        c,_=rm.compile_instances(ROOT,req)
        with self.assertRaises(ValueError):bs.measure_geometry(c)

    def test_clocks_must_match_exactly_not_rounded(self):
        # A changed but still nominally valid clock cannot join this profile.
        from unittest.mock import patch
        old=rm.load_recorded_trial
        def altered(root,report,label,stage):
            result=list(old(root,report,label,stage))
            if label=='whole_right_1000hz':result[0][100]['time_seconds']+=1e-12
            return result
        with patch.object(rm,'load_recorded_trial',altered),self.assertRaisesRegex(ValueError,'clock'):
            rm.compile_instances(ROOT,self.request)

    def test_different_sample_counts_rejected(self):
        from unittest.mock import patch
        old=rm.load_recorded_trial
        def altered(root,report,label,stage):
            result=list(old(root,report,label,stage))
            if label=='whole_right_1000hz':result[0].pop()
            return result
        with patch.object(rm,'load_recorded_trial',altered),self.assertRaises(ValueError):rm.compile_instances(ROOT,self.request)

    def test_annotation_registry_matches_immutable_recordings(self):
        p=rm.annotation_provenance(self.clip);self.assertEqual(p['instances'],self.clip['motion']['instances'])
        self.assertEqual(p['recordings'],self.clip['motion']['recordings'])
        p['instances'][0]['id']='edit';self.assertEqual(self.clip['motion']['instances'][0]['id'],'dancer_001')
        self.assertIsNone(rm.annotation_provenance(self.prior))

    def test_no_new_physics_or_training_claim(self):
        self.assertFalse(self.receipt['coupled_dynamics']);self.assertEqual(self.receipt['simulation_steps_performed'],0)
        self.assertFalse(self.receipt['retargeting_or_floor_repair'])


class Requests(unittest.TestCase):
    def reject(self,fn):
        r=request();fn(r)
        with self.assertRaises((ValueError,KeyError,TypeError)):rm.validate_instance_request(r)
    def test_zero_and_eleven_rejected(self):
        for count in (0,11):
            r=request(10);r['instances']=r['instances'][:count] if count==0 else r['instances']+[r['instances'][0]]
            with self.assertRaises(ValueError):rm.validate_instance_request(r)
    def test_duplicate_identity_rejected(self):self.reject(lambda r:r['instances'][1].update(id='dancer_001'))
    def test_unsafe_identity_rejected(self):self.reject(lambda r:r['instances'][0].update(id='../bad'))
    def test_nonfinite_or_boolean_translation_rejected(self):
        for v in (float('nan'),float('inf'),True):self.reject(lambda r:r['instances'][0].update(translation_xy_m=[v,0]))
    def test_vertical_rotation_scale_and_time_flags_rejected(self):
        for field in ('translation_z','rotation','scale','offset_s','loop','fix_feet'):
            self.reject(lambda r:r['instances'][0].__setitem__(field,1))
    def test_three_component_translation_rejected(self):self.reject(lambda r:r['instances'][0].update(translation_xy_m=[0,0,0]))
    def test_unknown_request_schema_rejected(self):self.reject(lambda r:r.update(schema='other'))
    def test_source_path_escape_and_symlink_rejected(self):
        for path in ('../report.json','/etc/passwd','data/../report.json'):
            r=request(1);r['instances'][0]['report']=path
            with self.assertRaises(ValueError):rm.compile_instances(ROOT,r)
    def test_absent_trial_rejected(self):
        r=request(1);r['instances'][0]['trial']='absent'
        with self.assertRaises(ValueError):rm.compile_instances(ROOT,r)
    def test_unknown_motion_cannot_bypass_reconstruction(self):
        c={'motion':{'model':'other'}}
        with self.assertRaises(ValueError):rm.validate_recorded_clip(c,ROOT)
    def test_single_canonical_decoder_no_second_renderer(self):
        tree=ast.parse((ROOT/'src/recorded_motion.py').read_text())
        functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        for name in ('compile_import','compile_instances'):
            calls={n.func.id for n in ast.walk(functions[name]) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
            self.assertIn('load_recorded_trial',calls)
        self.assertEqual(sum(n.name=='read_recording' for n in tree.body if isinstance(n,ast.FunctionDef)),1)
        self.assertNotIn('import bpy',(ROOT/'src/recorded_motion.py').read_text())
        self.assertNotIn('import mujoco',(ROOT/'src/recorded_motion.py').read_text())


if __name__=='__main__':
    print('Actual recording/placement math; no native Blender or coupled simulation.',flush=True)
    unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
