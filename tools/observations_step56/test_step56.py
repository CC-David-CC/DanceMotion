#!/usr/bin/env python3
"""Actual accepted images/source joins plus constructed causal-delivery edge cases.
No rendering, physics, rays, training, networking or new perception evidence.
"""
from __future__ import annotations
import argparse
import copy
from dataclasses import asdict, fields, replace
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from dm56_shared import bind,HERE,WORK,VIEW,RETURN

p=argparse.ArgumentParser();p.add_argument('--project',required=True);args,rest=p.parse_known_args()
ROOT=Path(args.project).resolve();bind(ROOT)
from dm55_io import ContractError,require,strict,encoded,safe,publish,file_hash,Store
from dm55_catalog import Catalog,SensorInput,PROFILE,validate_splits
from dm56_adapter import load_accepted,build_catalog,check_source,package_check,ANNOTATIONS
from dm56_temporal import CausalHistory,TemporalReader,packet_metadata,build_schedules,replay,MAX_HISTORY
from dm56_verify import verify_catalog,verify_delivery
from dm56_review import render_page
from dm56_workflow import unoccupied,archive_result

A=None;C=None;S=None

def accepted():
    global A,C,S
    if A is None:
        A=load_accepted(ROOT);C=build_catalog(A);S=build_schedules(C)
    return A,C,S

def sensor(stream='stream_a',time=1.0,token=None):
    return SensorInput(token or f'obs_{stream}_{time}',stream,time,1,1,b'constructed-image')

def clone(c):return Catalog(c.observations,c.supervision,c.assets)

def first_oid(c):return sorted(c.by_id)[0]

class CausalTests(unittest.TestCase):
    def test_single_view_is_one_actual_observation(self):
        r=sensor();p=CausalHistory().advance(1,[r]);self.assertEqual(p.new_observations,(r,));self.assertEqual(len(p.histories),1)
    def test_first_empty_tick_has_no_fake_stream(self):
        p=CausalHistory().advance(1,[]);self.assertEqual(p.new_observations,());self.assertEqual(p.histories,())
    def test_gap_preserves_history_with_increasing_age(self):
        h=CausalHistory();x=sensor();h.advance(1,[x]);p=h.advance(2,[])
        self.assertEqual(p.new_observations,());self.assertEqual(p.histories[0].observations,(x,));self.assertEqual(p.histories[0].newest_age_s,1)
    def test_restored_stream_keeps_old_history_without_backfill(self):
        h=CausalHistory();a=sensor(time=1);b=sensor(time=4);h.advance(1,[a]);h.advance(2,[]);h.advance(3,[]);p=h.advance(4,[b])
        self.assertEqual(p.histories[0].observations,(a,b));self.assertEqual(p.histories[0].newest_age_s,0)
    def test_future_sample_rejected(self):
        with self.assertRaises(ContractError):CausalHistory().advance(1,[sensor(time=2)])
    def test_stale_sample_not_relabelled_current(self):
        with self.assertRaises(ContractError):CausalHistory().advance(2,[sensor(time=1)])
    def test_clock_not_rounded(self):
        with self.assertRaises(ContractError):CausalHistory().advance(1,[sensor(time=1.0000000001)])
    def test_nonfinite_and_boolean_event_time(self):
        for t in [True,False,float('nan'),float('inf'),-float('inf')]:
            with self.subTest(t=t),self.assertRaises(ContractError):CausalHistory().advance(t,[])
    def test_nonfinite_and_boolean_sensor_time(self):
        for t in [True,float('nan'),float('inf')]:
            with self.subTest(t=t),self.assertRaises(ContractError):CausalHistory().advance(1,[sensor(time=t)])
    def test_backward_tick_rejected(self):
        h=CausalHistory();h.advance(2,[])
        with self.assertRaises(ContractError):h.advance(1,[])
    def test_duplicate_tick_rejected(self):
        h=CausalHistory();h.advance(2,[])
        with self.assertRaises(ContractError):h.advance(2,[])
    def test_duplicate_observation_rejected(self):
        x=sensor()
        with self.assertRaises(ContractError):CausalHistory().advance(1,[x,x])
    def test_two_samples_same_stream_rejected(self):
        with self.assertRaises(ContractError):CausalHistory().advance(1,[sensor(token='obs_a'),sensor(token='obs_b')])
    def test_reidentified_old_observation_rejected(self):
        h=CausalHistory();h.advance(1,[sensor(token='obs_x')])
        with self.assertRaises(ContractError):h.advance(2,[sensor(time=2,token='obs_x')])
    def test_invalid_event_is_not_partially_committed(self):
        h=CausalHistory();h.advance(1,[sensor()])
        with self.assertRaises(ContractError):h.advance(2,[sensor(time=2),sensor('stream_b',3)])
        p=h.advance(2,[sensor(time=2)]);self.assertEqual([x.timestamp_s for x in p.histories[0].observations],[1,2])
    def test_stream_order_is_not_temporal_order(self):
        rows=[sensor('stream_z'),sensor('stream_a')]
        a=CausalHistory().advance(1,rows);b=CausalHistory().advance(1,reversed(rows));self.assertEqual(a,b)
    def test_history_limit_eviction_retains_newest_received(self):
        h=CausalHistory(2)
        for i in range(5):p=h.advance(i,[sensor(time=i)])
        self.assertEqual([x.timestamp_s for x in p.histories[0].observations],[3,4])
    def test_invalid_history_limits(self):
        for n in [0,-1,True,1.5,4097]:
            with self.subTest(n=n),self.assertRaises(ContractError):CausalHistory(n)
    def test_returned_packet_is_immutable_and_old_snapshot_stays_old(self):
        h=CausalHistory();p=h.advance(1,[sensor()]);h.advance(2,[sensor(time=2)])
        self.assertEqual(len(p.histories[0].observations),1)
        with self.assertRaises(AttributeError):p.timestamp_s=3
    def test_only_shared_sensor_input_type_is_allowed(self):
        with self.assertRaises(ContractError):CausalHistory().advance(1,[asdict(sensor())])
    def test_bad_input_dimensions_or_payload_rejected(self):
        for x in [replace(sensor(),width=True),replace(sensor(),height=0),replace(sensor(),png_bytes=bytearray(b'x'))]:
            with self.subTest(x=x),self.assertRaises(ContractError):CausalHistory().advance(1,[x])
    def test_no_truth_fields_in_packet(self):
        p=CausalHistory().advance(1,[sensor()]);d=asdict(p)
        self.assertEqual(set(d),{'timestamp_s','new_observations','histories'})
        forbidden={'pose','world','camera','people','joints','projection','visibility','source_path'}
        self.assertFalse(any(k in str(d) for k in forbidden))
    def test_arbitrary_one_three_and_seven_streams(self):
        for n in [1,3,7]:
            h=CausalHistory();p=h.advance(1,[sensor('stream_'+str(i)) for i in range(n)])
            self.assertEqual(len(p.histories),n)
    def test_no_history_borrowing_between_streams(self):
        h=CausalHistory();h.advance(1,[sensor('a')]);p=h.advance(2,[sensor('b',2)])
        self.assertEqual([len(x.observations) for x in p.histories],[1,1]);self.assertEqual(p.histories[0].newest_age_s,1)

class ActualSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.a,cls.c,cls.s=accepted()
    def test_exact_hundred_original_observations(self):
        self.assertEqual(len(self.c.by_id),100);self.assertEqual(len(self.c.stream_ids),4)
    def test_25_original_timestamps_not_nominal_replacements(self):
        times=sorted({r['timestamp_s'] for r in self.c.by_id.values()})
        self.assertEqual(times,[f['time_seconds'] for f in self.a.annotations['frames']]);self.assertNotEqual(times[0],7.0)
    def test_every_stream_has_25_ordered_original_images(self):
        for s in self.c.stream_ids:
            ids=self.c.history(s);self.assertEqual(len(ids),25)
            self.assertEqual([self.c.by_id[x]['timestamp_s'] for x in ids],sorted(self.c.by_id[x]['timestamp_s'] for x in ids))
    def test_existing_reader_returns_identical_original_bytes(self):
        for oid,row in self.c.by_id.items():
            x,=self.c.inputs(self.a.store,[oid]);asset=self.c.assets[row['image_asset_id']]
            self.assertEqual(hashlib.sha256(x.png_bytes).hexdigest(),asset['sha256'])
    def test_source_reference_integrity_all_labels(self):
        stats=verify_catalog(self.c,self.a);self.assertEqual(stats['group_order_checks'],1600)
        self.assertEqual(stats['unique_2d_projection_labels_referenced'],6400)
    def test_two_person_world_is_not_ten_person_world(self):
        self.assertNotIn(self.a.world_id,self.a.prior.supervision['episodes'])
        for oid in self.c.by_id:
            truth=self.c.supervised(oid);state=self.a.store.resolve(truth['world_sample']['source_state_ref'])
            self.assertEqual([p['id'] for p in state['people']],['dancer_001','dancer_002'])
    def test_related_lineage_remains_related(self):
        ep=next(iter(self.c.supervision['episodes'].values()));old=next(iter(self.a.prior.supervision['episodes'].values()))
        self.assertEqual(ep['lineage_tokens'],old['lineage_tokens']);self.assertEqual(ep['leakage_group_id'],old['leakage_group_id'])
    def test_surface_measurement_is_null_not_false_visibility(self):
        for v in self.c.supervision['views'].values():
            self.assertIsNone(v['surface_queries_ref']);self.assertEqual(v['surface_query_indices'],[])
            self.assertEqual(v['surface_measurement_status'],'not_measured');self.assertNotIn('visible',v)
    def test_mutated_surface_availability_rejected(self):
        c=clone(self.c);next(iter(c.supervision['views'].values()))['surface_measurement_status']='unobstructed'
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_foreign_ten_person_surface_reference_rejected(self):
        c=clone(self.c);v=next(iter(c.supervision['views'].values()));v.update(copy.deepcopy(next(iter(self.a.prior.supervision['views'].values()))))
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_wrong_camera_reference_rejected(self):
        c=clone(self.c);v=next(iter(c.supervision['views'].values()));v['camera_sample_ref']['pointer']='/cameras/room_SW'
        if v['source_camera_id']=='room_SW':v['camera_sample_ref']['pointer']='/cameras/room_NE'
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_wrong_world_pointer_rejected(self):
        c=clone(self.c);next(iter(c.supervision['world_samples'].values()))['source_state_ref']['pointer']='/frames/0'
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_wrong_image_asset_rejected(self):
        c=clone(self.c);items=list(c.by_id.values());items[0]['image_asset_id']=items[1]['image_asset_id']
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_wrong_projected_labels_pointer_rejected(self):
        c=clone(self.c);v=next(iter(c.supervision['views'].values()));v['projected_labels_ref']['pointer']='/images/99/people'
        with self.assertRaises(ContractError):verify_catalog(c,self.a)
    def test_catalog_build_deterministic_and_not_mutating_source(self):
        before=encoded(self.a.annotations);other=build_catalog(self.a)
        self.assertEqual(other.observations,self.c.observations);self.assertEqual(other.supervision,self.c.supervision)
        self.assertEqual(encoded(self.a.annotations),before)
    def test_generic_reader_structure_unchanged(self):
        self.assertEqual(Path(sys.modules['dm55_catalog'].__file__).resolve(),ROOT/'tools/observations_step55/dm55_catalog.py')
        self.assertEqual({f.name for f in fields(SensorInput)}, {'observation_token','stream_token','timestamp_s','width','height','png_bytes'})
    def test_375_real_groups_same_world_under_permutation(self):
        groups=self.c.all_groups(budget=400);self.assertEqual(len(groups),375)
        for g in groups:
            self.assertEqual(self.c.group(reversed(g['observation_ids'])),g)
            self.assertEqual(self.c.group_target(g),self.c.group_target(self.c.group(g['observation_ids'][:1])))
    def test_privileged_observation_field_rejected(self):
        o=copy.deepcopy(self.c.observations);o['items'][0]['world_pose']=[1,2,3]
        with self.assertRaises(ContractError):Catalog(o,self.c.supervision,self.c.assets)

    def test_related_scene_split_cannot_cross_train_and_validation(self):
        other=self.a.prior
        o=copy.deepcopy(self.c.observations);o['items']+=copy.deepcopy(other.observations['items'])
        t=copy.deepcopy(self.c.supervision)
        for key in ('episodes','world_samples','views','sessions','bindings'):t[key].update(copy.deepcopy(other.supervision[key]))
        assets={**self.c.assets,**other.assets};combined=Catalog(o,t,assets)
        assign={oid:('train' if oid in self.c.by_id else 'validation') for oid in combined.by_id}
        with self.assertRaises(ContractError):validate_splits(combined,assign)
    def test_reader_cannot_switch_from_two_people_to_ten_mid_history(self):
        other=self.a.prior
        o=copy.deepcopy(self.c.observations);o['items']+=copy.deepcopy(other.observations['items'])
        t=copy.deepcopy(self.c.supervision)
        for key in ('episodes','world_samples','views','sessions','bindings'):t[key].update(copy.deepcopy(other.supervision[key]))
        combined=Catalog(o,t,{**self.c.assets,**other.assets});reader=TemporalReader(combined,self.a.store)
        first=self.s['scenarios'][-1]['events'][0];reader.advance(first['timestamp_s'],first['observation_ids'])
        later=next(oid for oid,r in other.by_id.items() if r['timestamp_s']>10)
        with self.assertRaises(ContractError):reader.advance(other.by_id[later]['timestamp_s'],[later])
        next_event=self.s['scenarios'][-1]['events'][1]
        result=reader.advance(next_event['timestamp_s'],next_event['observation_ids'])
        self.assertEqual(len(result.new_observations),4)

class DeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a,cls.c,cls.s=accepted();cls.membership=cls.s['scenarios'][-1]
        cls.trace={'schema':'dancemotion.temporal_delivery_trace.v1','scenarios':{s['id']:replay(cls.c,cls.a.store,s['events']) for s in cls.s['scenarios']}}
    def test_all_fixed_subsets_and_membership(self):
        self.assertEqual(len(self.s['scenarios']),16)
        self.assertEqual([len(e['observation_ids']) for e in self.membership['events']],[4]*5+[2]*5+[1]*5+[0]*5+[4]*5)
    def test_full_delivery_oracle(self):
        result=verify_delivery(self.c,self.a.store,self.s,self.trace)
        self.assertEqual(result['delivery_ticks_checked'],400);self.assertEqual(result['delivered_records_across_scenarios'],855)
    def test_return_after_gap_has_original_stream_ids(self):
        packets=self.trace['scenarios'][self.membership['id']]
        self.assertEqual({h['stream_token'] for h in packets[0]['histories']},{h['stream_token'] for h in packets[20]['histories']})
    def test_membership_withheld_frames_do_not_appear_later(self):
        received={oid for e in self.membership['events'] for oid in e['observation_ids']}
        withheld=set(self.c.by_id)-received;self.assertEqual(len(withheld),45)
        for p in self.trace['scenarios'][self.membership['id']]:
            for h in p['histories']:self.assertFalse(withheld.intersection(h['observation_ids']))
    def test_zero_view_stage_has_stale_history_but_no_current_images(self):
        packets=self.trace['scenarios'][self.membership['id']]
        for p in packets[15:20]:
            self.assertEqual(p['new_observation_ids'],[]);self.assertEqual(len(p['histories']),4)
            self.assertTrue(all(h['newest_age_s']>0 for h in p['histories']))
    def test_new_observation_on_restore_does_not_clear_earlier_history(self):
        stream=self.c.stream_ids[-1];p=self.trace['scenarios'][self.membership['id']][20]
        h=next(h for h in p['histories'] if h['stream_token']==stream)
        self.assertEqual(h['observation_ids'],self.c.history(stream)[:5]+[self.c.history(stream)[20]])
    def test_temporal_reader_uses_shared_catalog_inputs(self):
        reader=TemporalReader(self.c,self.a.store)
        event=self.membership['events'][0]
        with patch.object(self.c,'inputs',wraps=self.c.inputs) as f:
            p=reader.advance(event['timestamp_s'],event['observation_ids']);self.assertEqual(f.call_count,1)
        self.assertEqual(len(p.new_observations),4)
    def test_failed_future_delivery_does_not_advance_reader(self):
        reader=TemporalReader(self.c,self.a.store);a,b=self.membership['events'][:2]
        with self.assertRaises(ContractError):reader.advance(a['timestamp_s'],b['observation_ids'])
        p=reader.advance(a['timestamp_s'],a['observation_ids']);self.assertEqual(len(p.new_observations),4)
    def test_unknown_observation_rejected(self):
        with self.assertRaises(ContractError):TemporalReader(self.c,self.a.store).advance(7,['obs_unknown'])
    def test_string_is_not_an_id_collection(self):
        with self.assertRaises(ContractError):TemporalReader(self.c,self.a.store).advance(7,first_oid(self.c))
    def test_future_history_corruption_rejected(self):
        bad=copy.deepcopy(self.trace);key=self.membership['id'];h=bad['scenarios'][key][0]['histories'][0]
        h['observation_ids'].append(self.c.history(h['stream_token'])[-1])
        with self.assertRaises(ContractError):verify_delivery(self.c,self.a.store,self.s,bad)
    def test_stale_age_corruption_rejected(self):
        bad=copy.deepcopy(self.trace);bad['scenarios'][self.membership['id']][17]['histories'][0]['newest_age_s']=0
        with self.assertRaises(ContractError):verify_delivery(self.c,self.a.store,self.s,bad)
    def test_changed_delivery_schedule_rejected(self):
        s=copy.deepcopy(self.s);s['scenarios'][-1]['events'][15]['observation_ids']=s['scenarios'][-1]['events'][14]['observation_ids']
        with self.assertRaises(ContractError):verify_delivery(self.c,self.a.store,s,self.trace)
    def test_backward_inspection_recreates_causal_prefix(self):
        events=self.membership['events'];short=replay(self.c,self.a.store,events[:4])
        self.assertEqual(short,self.trace['scenarios'][self.membership['id']][:4])
    def test_history_samples_are_increasing_and_bounded(self):
        for packets in self.trace['scenarios'].values():
            for p in packets:
                for h in p['histories']:
                    times=[self.c.by_id[x]['timestamp_s'] for x in h['observation_ids']]
                    self.assertLessEqual(len(times),8);self.assertEqual(times,sorted(set(times)));self.assertLessEqual(times[-1],p['timestamp_s'])
    def test_page_references_original_images_and_marks_supervision(self):
        page=render_page(self.c,self.a.store,self.s,self.trace).decode()
        self.assertIn('PRIVILEGED_DIAGNOSTIC_NOT_MODEL_INPUT',page);self.assertIn('not measured',page)
        self.assertNotIn('data:image',page);self.assertIn('section id="privileged" hidden',page)
        for im in self.a.annotations['images']:self.assertIn('../capture_step52_sequence/'+Path(im['path']).name,page)
    def test_page_is_deterministic(self):
        self.assertEqual(render_page(self.c,self.a.store,self.s,self.trace),render_page(self.c,self.a.store,self.s,self.trace))

class FileTests(unittest.TestCase):
    def test_package_manifest(self):self.assertTrue(package_check())
    def test_all_sources_compile(self):
        for p in HERE.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
    def test_shared_sources_are_unchanged(self):
        a,_,_=accepted()
        for rel,sha in a.hashes.items():self.assertEqual(file_hash(safe(ROOT,rel)),sha)
    def test_existing_outputs_refused(self):
        for rel in [WORK,VIEW,RETURN]:
            with self.subTest(rel=rel),tempfile.TemporaryDirectory() as td:
                r=Path(td);p=r/rel;p.parent.mkdir(parents=True)
                if rel.endswith('.zip'):p.write_bytes(b'preserve')
                else:p.mkdir()
                with self.assertRaises(ContractError):unoccupied(r)
    def test_symlink_output_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'data').symlink_to('/tmp',target_is_directory=True)
            with self.assertRaises(ContractError):unoccupied(root)
    def test_create_only_publication(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.json';publish(p,{'x':1})
            with self.assertRaises(FileExistsError):publish(p,{'x':2})
            self.assertEqual(strict(p.read_bytes()),{'x':1})
    def test_changed_image_rejected_by_shared_store(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td);(r/'a.png').write_bytes(b'changed')
            s=Store(r,{'x':{'path':'a.png','sha256':'0'*64,'kind':'rgb_image'}})
            with self.assertRaises(ContractError):s.read('x')
    def test_cold_binding_from_foreign_working_directory(self):
        code=f"import sys;sys.path.insert(0,{str(HERE)!r});from dm56_shared import bind;from pathlib import Path;bind(Path({str(ROOT)!r}));import dm56_temporal;assert 'bpy' not in sys.modules;assert 'mujoco' not in sys.modules"
        result=subprocess.run([sys.executable,'-B','-c',code],cwd='/tmp',capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
    def test_foreign_shared_module_rejected(self):
        code=f"import sys,types;sys.path.insert(0,{str(HERE)!r});m=types.ModuleType('dm55_catalog');m.__file__='/tmp/foreign.py';sys.modules['dm55_catalog']=m;from dm56_shared import bind;from pathlib import Path;bind(Path({str(ROOT)!r}))"
        result=subprocess.run([sys.executable,'-B','-c',code],cwd='/tmp',capture_output=True,text=True)
        self.assertNotEqual(result.returncode,0);self.assertIn('Foreign shared module',result.stderr)
    def test_no_model_or_native_modules_loaded(self):
        self.assertFalse({'bpy','mujoco','torch','tensorflow'}.intersection(sys.modules))
    def test_shared_package_still_checks(self):
        from dm55_adapter import package_check as check
        self.assertEqual(len(check()),13)

if __name__=='__main__':
    print('Actual accepted images and source references plus constructed delivery edge cases. No new native or learned evidence.',flush=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not result.wasSuccessful():sys.exit(1)
    print(f'STEP56_CONTRACT_TESTS_PASS tests={result.testsRun}',flush=True)
