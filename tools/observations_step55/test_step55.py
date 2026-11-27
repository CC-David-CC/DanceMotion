#!/usr/bin/env python3
"""Step55 pure selection contracts plus exact joins to the accepted source files.

This executes no renderer, physics engine, camera estimation or learned fusion.
"""
from __future__ import annotations
import argparse
import copy
from dataclasses import asdict, fields
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from dm55_io import *
from dm55_catalog import Catalog, PROFILE, SensorInput, validate_splits
from dm55_adapter import HERE, WORK, VIEW, RETURN, load_accepted, build_catalog, examples, check_source_correspondence, world_identity
from dm55_verify import verify_catalog, load_catalog, verify_output
from dm55_review import render_page, review_data
import workflow

ROOT=None
ACCEPTED=None
REAL=None

def real():
    global ACCEPTED, REAL
    if ACCEPTED is None:
        ACCEPTED=load_accepted(ROOT);REAL=build_catalog(ACCEPTED)
    return ACCEPTED,REAL

def clone(c):return Catalog(c.observations,c.supervision,c.assets)

def toy(n=3,times=(0.0,1.0,2.0)):
    """Selection-only fixture. It deliberately contains no native scene evidence."""
    assets={};rows=[]
    t={'schema':'dancemotion.observation_supervision.v1',
       'episodes':{'e':{'lineage_tokens':['experiment:fixture'],'split_assignment':'unassigned'}},
       'world_samples':{},'views':{},'sessions':{'s':{'episode_id':'e'}},'bindings':{}}
    for ti,time in enumerate(times):
        wid='w'+str(ti);t['world_samples'][wid]={'episode_id':'e','timestamp_s':time,'source_frame':ti+1,
              'source_state_ref':{'asset_id':'source','pointer':'/frames/'+str(ti)}}
        for j in range(n):
            oid=object_id('obs',[ti,j]);sid=object_id('stream',j);vid='v'+str((ti,j));aid='a'+str((ti,j))
            assets[aid]={'kind':'rgb_image','path':f'renders/toy_{ti}_{j}.png','sha256':'0'*64}
            rows.append({'id':oid,'stream_id':sid,'timestamp_s':time,'width':16,'height':16,'image_asset_id':aid})
            t['views'][vid]={'world_sample_id':wid,'source_camera_id':'arbitrary_device_'+str(j),
                            'surface_query_indices':[], 'camera_sample_ref':{'asset_id':'pose','pointer':f'/times/{ti}/cameras/{j}'}}
            t['bindings'][oid]={'view_id':vid,'appearance_session_id':'s'}
    return Catalog({'schema':'dancemotion.sensor_observations.v1','input_profile':PROFILE,'items':rows},t,assets)

def first_time(c):
    m=min(x['timestamp_s'] for x in c.by_id.values())
    return sorted(x['id'] for x in c.by_id.values() if x['timestamp_s']==m)


class IOTests(unittest.TestCase):
    def test_duplicate_json_key_rejected(self):
        with self.assertRaises(ContractError):strict('{"a":1,"a":2}')
    def test_nonfinite_json_rejected(self):
        for raw in ('{"a":NaN}','[Infinity]','[1e999]'):
            with self.subTest(raw=raw), self.assertRaises(ContractError):strict(raw)
    def test_json_float_roundtrip_preserves_original_clock(self):
        t=3.9999999999996705
        self.assertEqual(strict(encoded({'t':t}))['t'],t)
        self.assertNotEqual(t,4.0)
    def test_safe_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for p in ('../x','/tmp/x','a/../x','a//x','./x','a\\x',''):
                with self.subTest(p=p),self.assertRaises(ContractError):safe(root,p,exists=False)
    def test_symlink_parent_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'folder').mkdir();(root/'alias').symlink_to(root/'folder',target_is_directory=True)
            with self.assertRaises(ContractError):safe(root,'alias/x',exists=False)
    def test_create_only_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x';publish(p,{'a':1});before=p.read_bytes()
            with self.assertRaises(FileExistsError):publish(p,{'a':2})
            self.assertEqual(p.read_bytes(),before)
    def test_hash_change_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);(r/'x').write_bytes(b'a');h={'x':file_hash(r/'x')};recheck(r,h)
            (r/'x').write_bytes(b'b')
            with self.assertRaises(ContractError):recheck(r,h)
    def test_json_pointer_escaped_names(self):
        value={'a/b':{'~': [7,9]}}
        self.assertEqual(pointer(value,'/a~1b/~0/1'),9)
    def test_invalid_pointer_rejected(self):
        for p in ('a','/~2','/x/-1','/x/01','/x/2'):
            with self.subTest(p=p),self.assertRaises(ContractError):pointer({'x':[1]},p)
    def test_store_checks_hash_on_image_load(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);(r/'x.png').write_bytes(b'original')
            s=Store(r,{'a':{'path':'x.png','sha256':digest(b'original'),'kind':'rgb_image'}})
            self.assertEqual(s.read('a'),b'original');(r/'x.png').write_bytes(b'changed')
            with self.assertRaises(ContractError):s.read('a')
    def test_store_references_cannot_change_shape(self):
        s=Store(Path('.'),{})
        with self.assertRaises(ContractError):s.resolve({'asset_id':'x','pointer':'','fallback':'x'})
    def test_object_ids_independent_of_dictionary_order(self):
        self.assertEqual(object_id('x',{'a':1,'b':2}),object_id('x',{'b':2,'a':1}))


class SelectionTests(unittest.TestCase):
    def test_one_view_is_one_real_input(self):
        c=toy(1);g=c.group(first_time(c));self.assertEqual(len(g['observation_ids']),1)
    def test_one_three_and_seven_cameras_share_one_core(self):
        for n in (1,3,7):
            c=toy(n);self.assertEqual(len(c.all_groups()),3*((1<<n)-1))
            self.assertEqual(len(c.group(first_time(c))['observation_ids']),n)
    def test_camera_names_have_no_reserved_slots(self):
        c=toy(3);self.assertTrue(all(v['source_camera_id'].startswith('arbitrary_') for v in c.supervision['views'].values()))
        self.assertEqual(len(c.all_groups()),21)
    def test_order_independent_group_and_target(self):
        c=toy(7);ids=first_time(c);g=c.group(ids);t=c.group_target(g)
        rng=random.Random(55)
        for _ in range(30):rng.shuffle(ids);self.assertEqual(c.group(ids),g);self.assertEqual(c.group_target(c.group(ids)),t)
    def test_empty_group_rejected_but_empty_input_is_no_observation(self):
        c=toy()
        with self.assertRaises(ContractError):c.group([])
        self.assertEqual(c.inputs(Store(Path('.'),{}),[]),())
    def test_duplicate_observation_rejected(self):
        c=toy();oid=next(iter(c.by_id))
        with self.assertRaises(ContractError):c.group([oid,oid])
    def test_unknown_observation_rejected(self):
        with self.assertRaises(ContractError):toy().group(['missing'])
    def test_two_frames_from_one_stream_rejected(self):
        c=toy()
        with self.assertRaises(ContractError):c.group(c.history(c.stream_ids[0])[:2])
    def test_different_timestamps_not_rounded_together(self):
        c=toy(2,times=(1.0,1.0+1e-12));ids=[x['id'] for x in c.by_id.values()]
        with self.assertRaises(ContractError):c.group([ids[0],ids[3]])
    def test_alternate_lighting_not_extra_cameras(self):
        _,c=real();by={}
        for oid,b in c.supervision['bindings'].items():by.setdefault(b['view_id'],[]).append(oid)
        with self.assertRaises(ContractError):c.group(next(iter(by.values()))[:2])
    def test_other_scene_not_forced_into_shared_truth(self):
        c=toy(2,times=(1.0,));o=copy.deepcopy(c.observations);t=copy.deepcopy(c.supervision)
        t['episodes']['other']={'lineage_tokens':['other']};t['sessions']['other']={'episode_id':'other'}
        second=o['items'][1]['id'];b=t['bindings'][second];v=t['views'][b['view_id']]
        t['world_samples']['other']={'episode_id':'other','timestamp_s':1.0};v['world_sample_id']='other';b['appearance_session_id']='other'
        c=Catalog(o,t,c.assets)
        with self.assertRaises(ContractError):c.group(first_time(c))
    def test_subset_retains_exact_same_world_target(self):
        c=toy(4);ids=first_time(c);target=c.group_target(c.group(ids))
        for oid in ids:self.assertEqual(c.group_target(c.group([oid])),target)
    def test_per_observation_camera_sample_can_change_structurally(self):
        c=toy(1);refs=[c.supervised(oid)['view']['camera_sample_ref'] for oid in c.history(c.stream_ids[0])]
        self.assertEqual(len({r['pointer'] for r in refs}),3)
    def test_history_retains_temporal_order_not_input_list_order(self):
        c=toy();o=copy.deepcopy(c.observations);o['items'].reverse();c=Catalog(o,c.supervision,c.assets)
        for s in c.stream_ids:self.assertEqual([c.by_id[x]['timestamp_s'] for x in c.history(s)],[0.,1.,2.])
    def test_duplicate_stream_timestamp_rejected(self):
        c=toy();o=copy.deepcopy(c.observations);o['items'][1]['stream_id']=o['items'][0]['stream_id']
        with self.assertRaises(ContractError):Catalog(o,c.supervision,c.assets)
    def test_boolean_or_nonfinite_clock_rejected(self):
        c=toy()
        for time in (True,float('nan'),float('inf')):
            o=copy.deepcopy(c.observations);o['items'][0]['timestamp_s']=time
            with self.subTest(time=time),self.assertRaises(ContractError):Catalog(o,c.supervision,c.assets)
    def test_privileged_observation_field_rejected(self):
        c=toy()
        for field in ('camera_pose','person_ids','world_sample_id','source_camera_id','room_id','occlusion'):
            o=copy.deepcopy(c.observations);o['items'][0][field]={}
            with self.subTest(field=field),self.assertRaises(ContractError):Catalog(o,c.supervision,c.assets)
    def test_privileged_profile_change_rejected(self):
        c=toy();o=copy.deepcopy(c.observations);o['input_profile']['calibration_in_model_inputs']=True
        with self.assertRaises(ContractError):Catalog(o,c.supervision,c.assets)
    def test_constructor_owns_metadata_copies(self):
        c=toy();o=copy.deepcopy(c.observations);t=copy.deepcopy(c.supervision);d=Catalog(o,t,c.assets)
        o['items'].clear();t['bindings'].clear();self.assertEqual(len(d.by_id),9)
    def test_subset_budget_checked_before_expansion(self):
        with self.assertRaises(ContractError):toy(20,times=(0.,)).all_groups(budget=100)
    def test_split_lineage_cannot_leak_through_appearance(self):
        _,c=real();assign={x:'train' for x in c.by_id};validate_splits(c,assign);assign[next(iter(c.by_id))]='test'
        with self.assertRaises(ContractError):validate_splits(c,assign)
    def test_incomplete_split_plan_rejected(self):
        with self.assertRaises(ContractError):validate_splits(toy(),{})
    def test_group_cannot_reidentify_itself(self):
        c=toy();g=c.group(first_time(c));g['id']='fake'
        with self.assertRaises(ContractError):c.group_target(g)


class RealSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.a,cls.c=real()
    def test_real_source_boundary_and_query_joins(self):
        check_source_correspondence(self.a)
    def test_real_counts_and_all_orderings(self):
        s=verify_catalog(self.c,self.a)
        self.assertEqual(s['observations'],36);self.assertEqual(s['groups'],135)
        self.assertEqual(s['group_permutation_checks'],576)
        self.assertEqual(s['groups_by_view_count'],{'1':36,'2':54,'3':36,'4':9})
    def test_three_world_states_not_one_per_appearance(self):
        self.assertEqual(len(self.c.supervision['world_samples']),3)
        self.assertEqual(len(self.c.supervision['views']),12)
    def test_no_copy_of_pose_or_projection_values_in_index(self):
        serialized=json.dumps(self.c.supervision)
        for key in ('root_position','local_rotations','pixel_xy','joint_world_m','triangle_world'):
            self.assertNotIn('"'+key+'"',serialized)
    def test_original_exact_timestamps(self):
        expected={f['time_seconds'] for f in self.a.annotations['single_small']['frames']}
        actual={x['timestamp_s'] for x in self.c.by_id.values()}
        self.assertEqual(actual,expected);self.assertNotEqual(actual,{4.,7.5,11.})
    def test_every_image_input_has_original_bytes_and_no_truth(self):
        inputs=self.c.inputs(self.a.store,sorted(self.c.by_id))
        self.assertEqual(len(inputs),36)
        for x in inputs:
            self.assertEqual(set(asdict(x)),{'observation_token','stream_token','timestamp_s','width','height','png_bytes'})
            self.assertTrue(x.png_bytes.startswith(b'\x89PNG\r\n\x1a\n'))
            self.assertNotIn('room_',x.stream_token)
    def test_all_histories_sparse_and_strict(self):
        self.assertEqual(len(self.c.stream_ids),12)
        for s in self.c.stream_ids:
            times=[self.c.by_id[x]['timestamp_s'] for x in self.c.history(s)]
            self.assertEqual(len(times),3);self.assertGreater(times[1]-times[0],3.0)
    def test_membership_demo_four_two_one_without_padding(self):
        steps=examples(self.c)['membership_demo']['steps']
        self.assertEqual([len(x['observation_ids']) for x in steps],[4,2,1])
    def test_reference_camera_pointer_swap_rejected(self):
        c=clone(self.c);views=list(c.supervision['views'].values());views[0]['camera_sample_ref']=views[1]['camera_sample_ref']
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_projection_pointer_swap_rejected(self):
        c=clone(self.c);views=list(c.supervision['views'].values());views[0]['projected_labels_ref']=views[1]['projected_labels_ref']
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_wrong_world_source_pointer_rejected(self):
        c=clone(self.c);w=next(iter(c.supervision['world_samples'].values()));w['source_state_ref']['pointer']='/frames/0'
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_wrong_obstruction_pointer_rejected(self):
        c=clone(self.c);v=next(iter(c.supervision['views'].values()));v['surface_query_indices'][0]=3839
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_missing_obstruction_reference_rejected(self):
        c=clone(self.c);next(iter(c.supervision['views'].values()))['surface_query_indices'].pop()
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_wrong_image_swap_rejected(self):
        c=clone(self.c);rows=list(c.by_id.values());rows[0]['image_asset_id']=rows[1]['image_asset_id']
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_wrong_truth_identity_rejected(self):
        c=clone(self.c);v=next(iter(c.supervision['views'].values()));v['source_camera_id']='invented_camera'
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_wrong_lineage_or_split_rejected(self):
        for change in ('lineage','split'):
            c=clone(self.c);ep=next(iter(c.supervision['episodes'].values()))
            if change=='lineage':ep['lineage_tokens']=['unrelated']
            else:ep['split_assignment']='train'
            with self.subTest(change=change),self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_all_3840_query_indices_exactly_once(self):
        ids=[i for v in self.c.supervision['views'].values() for i in v['surface_query_indices']]
        self.assertEqual(sorted(ids),list(range(3840)))
    def test_reordering_adapter_images_preserves_observation_ids(self):
        # Source semantics unchanged; reorder only the input image list in a private copy.
        a=copy.copy(self.a);a.annotations=copy.deepcopy(self.a.annotations)
        for m in a.annotations.values():m['images'].reverse()
        c=build_catalog(a)
        self.assertEqual(self.c.observations,c.observations)
    def test_repeated_source_people_remain_ten_scene_instances(self):
        ep=next(iter(self.c.supervision['episodes'].values()));p=self.a.store.resolve(ep['recording_provenance'])
        self.assertEqual(len(p['recordings']),2);self.assertEqual(len({x['id'] for x in p['instances']}),10)
        self.assertEqual({x['source_person_id'] for x in p['instances']},{'physics_dancer_001'})
    def test_preview_is_marked_privileged_and_uses_unchanged_images(self):
        html=render_page(self.c,self.a.store,examples(self.c)).decode()
        self.assertIn('privileged supervision overlays',html);self.assertNotIn('checked id="overlay"',html)
        data=review_data(self.c,self.a.store,examples(self.c))
        self.assertEqual(len(data['observations']),36);self.assertEqual(len(data['views']),12)
        for o in data['observations'].values():
            self.assertTrue(o['image_url'].startswith('../capture_step'))
    def test_review_bytes_are_stable_after_disk_serialization(self):
        reopened=Catalog(strict(encoded(self.c.observations)),strict(encoded(self.c.supervision)),strict(encoded(self.c.assets)))
        before=render_page(self.c,self.a.store,examples(self.c))
        after=render_page(reopened,self.a.store,strict(encoded(examples(self.c))))
        self.assertEqual(before,after)
    def test_input_boundary_rejects_non_image_bytes(self):
        oid=next(iter(self.c.by_id))
        with mock.patch.object(self.a.store,'read',return_value=b'{"world_truth":"must not reach image input"}'):
            with self.assertRaises(ContractError):self.c.inputs(self.a.store,[oid])
    def test_catalog_build_is_deterministic(self):
        again=build_catalog(self.a)
        self.assertEqual(encoded(again.observations),encoded(self.c.observations))
        self.assertEqual(encoded(again.supervision),encoded(self.c.supervision))
    def test_complete_world_identity_matches_accepted_source(self):
        self.assertEqual(self.a.world_id,world_identity(self.a.source))
    def test_world_identity_excludes_rig_lighting_and_inspector(self):
        changed=copy.copy(self.a.source);changed['stage']=copy.deepcopy(self.a.source['stage'])
        changed['stage']['capture_rig']['cameras'].append({'id':'an_added_camera'})
        changed['stage']['lighting']['world_strength']=0.5
        changed['stage']['inspection_start']['lens_mm']=33
        self.assertEqual(world_identity(changed),world_identity(self.a.source))
    def test_world_identity_changes_with_actual_recorded_state(self):
        changed=copy.copy(self.a.source);changed['frames']=list(self.a.source['frames'])
        changed['frames'][0]=copy.deepcopy(changed['frames'][0])
        changed['frames'][0]['people'][0]['root_position'][0]+=0.001
        self.assertNotEqual(world_identity(changed),world_identity(self.a.source))
    def test_no_native_or_learning_modules_imported(self):
        # Disable environment site hooks, then prohibit third-party imports.
        # This checks our dependency contract rather than the host's preload policy.
        code = """import sys, importlib.abc
class NoNative(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('bpy','mujoco','torch','tensorflow','numpy'):
            raise AssertionError('Unexpected dependency: '+fullname)
sys.meta_path.insert(0, NoNative())
sys.path.insert(0, PACKAGE)
from dm55_adapter import load_accepted, build_catalog
from pathlib import Path
a=load_accepted(Path(PROJECT)); c=build_catalog(a)
assert len(c.by_id)==36
print('STDLIB_ONLY_BIND_OK')
""".replace('PACKAGE',repr(str(HERE))).replace('PROJECT',repr(str(ROOT)))
        result=subprocess.run([sys.executable,'-S','-B','-c',code],check=True,capture_output=True,text=True)
        self.assertIn('STDLIB_ONLY_BIND_OK',result.stdout)


class WorkflowTests(unittest.TestCase):
    def test_output_guard_precedes_any_work(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/WORK).mkdir(parents=True);(root/WORK/'keep').write_bytes(b'keep')
            with mock.patch('workflow.load_accepted',side_effect=AssertionError('must not load')):
                with self.assertRaises(ContractError):workflow.run(root)
            self.assertEqual((root/WORK/'keep').read_bytes(),b'keep')
    def test_existing_view_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/VIEW).mkdir(parents=True)
            with self.assertRaises(ContractError):workflow.unoccupied(root)
    def test_existing_return_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'data').mkdir();(root/RETURN).write_bytes(b'old')
            with self.assertRaises(ContractError):workflow.unoccupied(root)
            self.assertEqual((root/RETURN).read_bytes(),b'old')
    def test_output_symlink_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'data').mkdir();(root/'renders').mkdir();(root/WORK).symlink_to(root/'renders',target_is_directory=True)
            with self.assertRaises(ContractError):workflow.unoccupied(root)
    def test_cold_process_import_and_real_binding(self):
        code='import sys;sys.path.insert(0,'+repr(str(HERE))+');from dm55_adapter import *;a=load_accepted(Path('+repr(str(ROOT))+'));c=build_catalog(a);assert len(c.by_id)==36;assert "bpy" not in sys.modules;assert "mujoco" not in sys.modules;print("COLD_BIND_OK")'
        result=subprocess.run([sys.executable,'-B','-c',code],check=True,capture_output=True,text=True)
        self.assertIn('COLD_BIND_OK',result.stdout)
    def test_new_sources_compile(self):
        for p in HERE.glob('*.py'):compile(p.read_text(),str(p),'exec')
    def test_workflow_has_no_renderer_simulator_installer(self):
        text=(HERE/'workflow.py').read_text()
        for forbidden in ('pip install','uv pip','import bpy','mj_step','bpy.ops','shutil.copytree'):
            self.assertNotIn(forbidden,text)
    def test_manifest_lists_all_runtime_sources(self):
        expected=strict((HERE/'SHA256SUMS.json').read_bytes())
        for p in HERE.glob('*.py'):self.assertEqual(expected[p.name],file_hash(p))
        self.assertEqual(expected['review.js'],file_hash(HERE/'review.js'))


def main():
    global ROOT
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',required=True)
    args,unittest_args=p.parse_known_args();ROOT=Path(args.project).expanduser().resolve()
    print('Actual Step54 source files plus constructed selection edge cases; no new native geometry or learned model.',flush=True)
    program=unittest.main(argv=[sys.argv[0]]+unittest_args,exit=False,verbosity=2)
    if not program.result.wasSuccessful():raise SystemExit(1)
    print('STEP55_CONTRACT_TESTS_PASS tests='+str(program.result.testsRun),flush=True)
if __name__=='__main__':main()
