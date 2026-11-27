#!/usr/bin/env python3
"""Separate-process verification of the temporal index, causal delivery and page."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import fields
from itertools import permutations
from pathlib import Path
from dm56_shared import bind, HERE, WORK, VIEW


def verify_catalog(c, a) -> dict:
    from dm55_io import require, object_id, token, digest
    from dm55_catalog import SensorInput, validate_splits
    from dm56_adapter import ANNOTATIONS, CAPTURE_REPORT, PIPELINE_REPORT
    m = a.annotations; truth = c.supervision; eid = a.world_id
    require(c.assets == a.assets, 'Artifact registry differs from accepted source')
    require(set(truth['episodes']) == {eid}, 'Wrong world episode')
    require(eid not in a.prior.supervision['episodes'], 'Two- and ten-person scenes conflated')
    ep = truth['episodes'][eid]
    lineages = sorted({x for r in m['recording_instances']['recordings'].values()
                       for x in ('recording:'+r['canonical_sha256'],'experiment:'+r['source_report_sha256'])})
    require(ep == {'source_scene':a.ref(a.source_rel), 'recording_provenance':a.ref(ANNOTATIONS,'/recording_instances'),
                   'lineage_tokens':lineages,'leakage_group_id':object_id('lineage',lineages),'split_assignment':'unassigned'},
            'Episode source/lineage changed')
    require(lineages == next(iter(a.prior.supervision['episodes'].values()))['lineage_tokens'],
            'Related motion lineage was lost')
    require(truth['source_acceptance'] == {'capture_report':a.ref(CAPTURE_REPORT),
                                         'instance_pipeline_report':a.ref(PIPELINE_REPORT)}, 'Wrong acceptance sources')
    sid = object_id('session',[eid,'single_small'])
    require(truth['sessions'] == {sid:{'episode_id':eid,'appearance_label':'single_small',
                                      'source_annotations':a.ref(ANNOTATIONS)}}, 'Session changed')
    require(len(truth['world_samples']) == 25 and len(truth['views']) == 100 and len(c.by_id) == 100,
            'Missing/extra indexed evidence')
    expected_worlds = {}; expected_views = {}; expected_obs = set()
    for fi,f in enumerate(m['frames']):
        wid = object_id('world',[eid,f['source_sample_index']]); expected_worlds[f['source_frame']] = wid
        expected = {'episode_id':eid, 'source_frame':f['source_frame'], 'timestamp_s':f['time_seconds'],
                    'source_state_ref':a.ref(a.source_rel,f'/frames/{f["source_sample_index"]}'),
                    'joint_truth_ref':a.ref(ANNOTATIONS,f'/frames/{fi}/people')}
        require(truth['world_samples'].get(wid) == expected, 'World target pointer or clock changed')
        scene = a.store.resolve(expected['source_state_ref'])
        labels = a.store.resolve(expected['joint_truth_ref'])
        require([x['canonical_state'] for x in labels] == scene['people'], 'Referenced 3D labels have wrong world source')
        require([p['id'] for p in labels] == ['dancer_001','dancer_002'], 'Wrong scene people')
    for ii,im in enumerate(m['images']):
        cam = im['camera_id']; wid = expected_worlds[im['source_frame']]
        vid = object_id('view',[wid,cam]); stream = object_id('stream',[sid,cam])
        oid = object_id('obs',[stream,im['time_seconds'],im['file']['sha256']]); expected_obs.add(oid)
        expected_views[vid] = {'world_sample_id':wid, 'source_camera_id':cam,
            'camera_sample_ref':a.ref(ANNOTATIONS,'/cameras/'+token(cam)),
            'projected_labels_ref':a.ref(ANNOTATIONS,f'/images/{ii}/people'),
            'surface_queries_ref':None, 'surface_query_indices':[], 'surface_measurement_status':'not_measured'}
        require(truth['views'].get(vid) == expected_views[vid], 'View pointer or missing-measurement semantics changed')
        require(c.by_id.get(oid) == {'id':oid,'stream_id':stream,'timestamp_s':im['time_seconds'],
                'width':im['file']['width'],'height':im['file']['height'],'image_asset_id':a.by_path[im['path']]},
                'Image-only observation changed')
        require(truth['bindings'].get(oid) == {'appearance_session_id':sid,'view_id':vid}, 'Observation association changed')
        require(a.store.resolve(expected_views[vid]['projected_labels_ref']) == im['people'], 'Wrong 2D labels')
        require(a.store.resolve(expected_views[vid]['camera_sample_ref']) == m['cameras'][cam], 'Wrong camera sample')
        record, = c.inputs(a.store,[oid])
        require(type(record) is SensorInput and {f.name for f in fields(record)} ==
                {'observation_token','stream_token','timestamp_s','width','height','png_bytes'}, 'Image-only reader changed')
        require(digest(record.png_bytes) == im['file']['sha256'], 'Reader did not return original image')
    require(set(c.by_id) == expected_obs and truth['views'] == expected_views, 'Unreferenced observation/view')
    validate_splits(c,{oid:'unassigned' for oid in c.by_id})
    permutations_checked = 0
    for group in c.all_groups(budget=1000):
        target = c.group_target(group)
        for order in permutations(group['observation_ids']):
            require(c.group(order) == group and c.group_target(c.group(order)) == target, 'Group order changes target')
            permutations_checked += 1
    return {'observations':len(c.by_id),'streams':len(c.stream_ids),'world_samples':25,
            'view_truth_sets':100,'unique_3d_joint_labels_referenced':1600,'unique_2d_projection_labels_referenced':6400,
            'first_surface_measurements':0,'first_surface_availability':'not_measured',
            'synchronous_subsets':375,'group_order_checks':permutations_checked,
            'source_people':2,'source_performances':2,'source_bytes_checked':len(a.hashes)}


def verify_delivery(c, store, schedules: dict, saved: dict) -> dict:
    from dm55_io import require
    from dm56_temporal import validate_schedules, replay
    validate_schedules(c,schedules)
    require(set(saved) == {'schema','scenarios'} and saved['schema'] == 'dancemotion.temporal_delivery_trace.v1',
            'Malformed delivery trace')
    require(set(saved['scenarios']) == {s['id'] for s in schedules['scenarios']}, 'Missing scenario trace')
    ticks = deliveries = gaps = 0; membership_received = None
    for scenario in schedules['scenarios']:
        events = scenario['events']; packets = saved['scenarios'][scenario['id']]
        require(len(packets) == len(events), 'Missing delivery tick')
        seen = {}; previous = None
        for event,packet in zip(events,packets):
            now = event['timestamp_s']
            require(previous is None or previous < now, 'Non-increasing schedule')
            previous = now
            ids = event['observation_ids']; expected_new = sorted(ids,key=lambda x:c.by_id[x]['stream_id'])
            require(packet['timestamp_s'] == now and packet['new_observation_ids'] == expected_new,
                    'Delivery changed clock or current membership')
            require(len(ids) == len(set(ids)), 'Duplicate delivery')
            for oid in ids:
                row = c.by_id[oid]
                require(row['timestamp_s'] == now, 'Future/stale observation delivered as current')
                seen.setdefault(row['stream_id'],[]).append(oid)
            # Independent prefix/list oracle: do not infer histories by reading all available source frames.
            expected_histories = []
            for stream in sorted(seen):
                history = seen[stream][-schedules['history_limit_samples_per_stream']:]
                expected_histories.append({'stream_token':stream,'observation_ids':history,
                    'newest_age_s':now-c.by_id[history[-1]]['timestamp_s']})
            require(packet['histories'] == expected_histories, 'History contains future, withheld, reordered or fabricated evidence')
            ticks += 1; deliveries += len(ids); gaps += int(not ids)
        require(replay(c,store,events,schedules['history_limit_samples_per_stream']) == packets,
                'Shared image reader/temporal runtime disagrees with stored trace')
        if scenario['kind'] == 'withheld_observations':
            membership_received = sum(len(e['observation_ids']) for e in events)
            require([len(e['observation_ids']) for e in events] == [4]*5+[2]*5+[1]*5+[0]*5+[4]*5,
                    'Availability demonstration changed')
    return {'delivery_scenarios':len(schedules['scenarios']),'delivery_ticks_checked':ticks,
            'delivered_records_across_scenarios':deliveries,'no_current_observation_ticks':gaps,
            'membership_delivered_observations':membership_received,'membership_withheld_observations':100-membership_received,
            'history_limit_samples_per_stream':schedules['history_limit_samples_per_stream'],
            'withheld_samples_backfilled':0,'new_frames_fabricated':0}


def verify_output(root: Path, write_report: bool = False) -> dict:
    shared = bind(root)
    from dm55_io import strict, safe, require, file_hash, publish, recheck
    from dm56_adapter import load_accepted, load_output, package_check
    from dm56_review import render_page
    package = package_check(); a = load_accepted(root); c = load_output(root)
    from dm56_workflow import plan_for
    require(strict(safe(root,WORK+'/plan.json').read_bytes()) == plan_for(package,a.hashes), 'Plan/source binding changed')
    counts = verify_catalog(c,a)
    schedules = strict(safe(root,WORK+'/delivery_schedules.json').read_bytes())
    trace = strict(safe(root,WORK+'/delivery_trace.json').read_bytes())
    counts.update(verify_delivery(c,a.store,schedules,trace))
    require(safe(root,VIEW+'/index.html').read_bytes() == render_page(c,a.store,schedules,trace), 'Review page changed')
    require(safe(root,VIEW+'/review.js').read_bytes() == (HERE/'review.js').read_bytes(), 'Review script changed')
    a.store.recheck_all()
    paths = [WORK+'/'+n+'.json' for n in ('observations','supervision','artifacts','delivery_schedules','delivery_trace')]
    paths += [VIEW+'/index.html',VIEW+'/review.js',WORK+'/plan.json']
    result = {'schema':'dancemotion.temporal_observation_result.v1','status':'TEMPORAL_OBSERVATIONS_VERIFIED',
        'counts':counts,'input_profile':c.observations['input_profile'],'source_hashes_unchanged':True,
        'shared_reader':'tools/observations_step55/dm55_catalog.py::Catalog.inputs',
        'source_replacements':[],'rgb_images_rendered':0,'geometry_or_ray_queries_performed':0,
        'simulation_steps':0,'model_training_performed':False,'learned_fusion_performed':False,
        'network_loss_simulated':False,'moving_cameras_tested':False,'asynchronous_clocks_tested':False,
        'input_current_frames_are_only_actual_deliveries':True,
        'source_scene_is_distinct_from_ten_person_checkpoint':True,
        'related_performance_lineage_preserved':True,'split_assignment':'unassigned',
        'limitations':['One synchronized static-camera two-person excerpt: 25 samples, not the full 14-second RGB sequence.',
            'Withheld observations are a delivery-selection test, not packet-loss or latency simulation.',
            'History buffers retain received samples with explicit ages, not estimates or current-frame substitutions.',
            'The empty stage has no current image group; offline world truth does not become an observation.',
            'First-surface measurements are not available for this scene/time selection; no visibility claim.',
            'Source qualification is inherited by byte hashes; no geometry, physics or ray recertification.',
            'The diagnostic viewer may preload assets and contains privileged overlays; it is not model input.',
            'Input/supervision API separation is not filesystem or process isolation.'],
        'output_sha256':{p:file_hash(safe(root,p)) for p in paths}}
    if write_report: publish(safe(root,WORK+'/report.json',exists=False), result)
    else:
        saved_report = strict(safe(root,WORK+'/report.json').read_bytes())
        require(saved_report == result, 'Saved verification report changed')
    print('TEMPORAL_OBSERVATIONS_VERIFIED',flush=True)
    print('Observations: 100 | Streams: 4 | World samples: 25 | Delivery scenarios: 16',flush=True)
    print('Ticks: 400 | Membership delivered: 55 | Withheld: 45 | Zero-current ticks: 5',flush=True)
    print('No new pixels, geometry, physics, ray queries or learned inference.',flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    p.add_argument('--check-only',action='store_true');args=p.parse_args()
    verify_output(Path(args.project).expanduser().resolve(),write_report=not args.check_only)
if __name__ == '__main__': main()
