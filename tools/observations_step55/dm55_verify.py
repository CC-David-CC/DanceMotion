#!/usr/bin/env python3
"""Reopen Step55 indices and check every source reference in a separate process."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import fields
from itertools import permutations
from pathlib import Path
from dm55_io import *
from dm55_catalog import Catalog, SensorInput, validate_splits
from dm55_adapter import load_accepted, examples, world_identity, WORK, VIEW, REPORT, LIGHTING, SURFACES


def load_catalog(root: Path) -> Catalog:
    o = strict(safe(root, WORK+'/observations.json').read_bytes())
    t = strict(safe(root, WORK+'/supervision.json').read_bytes())
    ar = strict(safe(root, WORK+'/artifacts.json').read_bytes())
    require(set(ar) == {'schema','items'} and ar['schema'] == 'dancemotion.artifact_registry.v1', 'Bad artifact registry')
    return Catalog(o,t,ar['items'])


def verify_catalog(c: Catalog, a) -> dict:
    require(c.assets == a.assets, 'Artifact registry differs from accepted sources')
    t = c.supervision; base = a.annotations['single_small']; base_rel = a.annotation_paths['single_small']
    require(t['source_acceptance'] == {'first_surface_report':a.ref(REPORT),'lighting_report':a.ref(LIGHTING)},
            'Changed acceptance source')
    require(len(t['episodes']) == 1, 'This adapter has exactly one source episode')
    eid,ep = next(iter(t['episodes'].items()))
    require(eid == a.world_id and ep['source_scene'] == a.ref(a.source_rel), 'Changed episode source')
    require(ep['recording_provenance'] == a.ref(base_rel,'/recording_instances'), 'Changed provenance reference')
    provenance=a.store.resolve(ep['recording_provenance'])
    lineages=sorted({x for r in provenance['recordings'].values()
                    for x in ('recording:'+r['canonical_sha256'],'experiment:'+r['source_report_sha256'])})
    require(ep['lineage_tokens'] == lineages and ep['leakage_group_id'] == object_id('lineage',lineages), 'Changed lineage')
    require(ep['split_assignment'] == 'unassigned', 'This step does not assign train/test splits')
    wf={f['source_frame']:(i,f) for i,f in enumerate(base['frames'])}
    require(len(t['world_samples'])==len(wf), 'World sample count differs')
    world_by_frame={}
    for wid,w in t['world_samples'].items():
        require(w['source_frame'] in wf and w['source_frame'] not in world_by_frame, 'Duplicate/unknown world sample')
        fi,f=wf[w['source_frame']];world_by_frame[w['source_frame']]=wid
        require(wid==object_id('world',[eid,f['source_sample_index']]), 'Changed world ID')
        require(w['episode_id']==eid and w['timestamp_s']==f['time_seconds'], 'World clock changed')
        require(w['source_state_ref']==a.ref(a.source_rel,f'/frames/{f["source_sample_index"]}'), 'World source pointer changed')
        require(w['joint_truth_ref']==a.ref(base_rel,f'/frames/{fi}/people'), '3D truth pointer changed')
        source=a.store.resolve(w['source_state_ref']);joints=a.store.resolve(w['joint_truth_ref'])
        require([p['canonical_state'] for p in joints]==source['people'], 'World state roundtrip failed')
    base_images={(im['source_frame'],im['camera_id']):(i,im) for i,im in enumerate(base['images'])}
    require(len(t['views'])==len(base_images), 'View truth count differs')
    checked_queries=set();count3d=0;count2d=0
    for vid,v in t['views'].items():
        w=t['world_samples'][v['world_sample_id']]; key=(w['source_frame'],v['source_camera_id'])
        require(key in base_images, 'Unknown view truth')
        ii,im=base_images[key]
        require(vid==object_id('view',[v['world_sample_id'],key[1]]), 'Changed view ID')
        require(v['camera_sample_ref']==a.ref(base_rel,'/cameras/'+token(key[1])), 'Camera sample pointer changed')
        require(v['projected_labels_ref']==a.ref(base_rel,f'/images/{ii}/people'), 'Projection pointer changed')
        require(v['surface_queries_ref']==a.ref(SURFACES,'/queries'), 'Obstruction source pointer changed')
        projections=a.store.resolve(v['projected_labels_ref'])
        require(projections==im['people'], 'Projected label roundtrip failed')
        count2d+=sum(len(p['joints']) for p in projections)
        query_indices=v['surface_query_indices']
        expected={i for i,q in enumerate(a.surfaces['queries']) if (q['source_frame'],q['camera_id'])==key}
        require(set(query_indices)==expected, 'Missing or misassociated obstruction index')
        require(not checked_queries.intersection(expected), 'Duplicated obstruction evidence')
        checked_queries.update(expected)
        require(a.store.resolve(v['camera_sample_ref'])==base['cameras'][key[1]], 'Calibration roundtrip failed')
    require(checked_queries==set(range(len(a.surfaces['queries']))), 'Unreferenced obstruction query')
    count3d=sum(len(p['joints_world_m']) for f in base['frames'] for p in f['people'])
    expected_session_ids={object_id('session',[eid,k]):k for k in a.annotations}
    require(set(t['sessions'])==set(expected_session_ids), 'Extra/missing appearance sessions')
    expected_image_keys=set();seen_image_keys=set()
    image_map={}
    for condition,m in a.annotations.items():
        for im in m['images']:
            key=(condition,im['source_frame'],im['camera_id']);expected_image_keys.add(key);image_map[key]=im
    for sid,session in t['sessions'].items():
        label=expected_session_ids[sid]
        require(session=={'episode_id':eid,'appearance_label':label,'source_annotations':a.ref(a.annotation_paths[label])},
                'Appearance session source changed')
    for oid,row in c.by_id.items():
        b=t['bindings'][oid];v=t['views'][b['view_id']];w=t['world_samples'][v['world_sample_id']]
        session=t['sessions'][b['appearance_session_id']]
        key=(session['appearance_label'],w['source_frame'],v['source_camera_id'])
        require(key in expected_image_keys and key not in seen_image_keys, 'Duplicate or missing observation association')
        seen_image_keys.add(key);im=image_map[key]
        sid=object_id('stream',[b['appearance_session_id'],im['camera_id']])
        require(row['stream_id']==sid and oid==object_id('obs',[sid,im['time_seconds'],im['file']['sha256']]), 'Routing token changed')
        require(row['image_asset_id']==a.by_path[im['path']], 'Cross-camera/time/appearance image swap')
        require(row['timestamp_s']==im['time_seconds'] and row['width']==im['file']['width'] and row['height']==im['file']['height'],
                'Observation dimensions or timestamp changed')
    require(seen_image_keys==expected_image_keys, 'Observation coverage differs from accepted images')
    records=c.inputs(a.store,sorted(c.by_id))
    require({f.name for f in fields(SensorInput)} == {'observation_token','stream_token','timestamp_s','width','height','png_bytes'},
            'Sensor input interface gained a privileged field')
    require(len(records)==len(c.by_id), 'Input record coverage mismatch')
    for x in records:
        row=c.by_id[x.observation_token]
        require(digest(x.png_bytes)==c.assets[row['image_asset_id']]['sha256'], 'Input pixels changed')
    groups=c.all_groups();permutation_checks=0
    for g in groups:
        target=c.group_target(g)
        for order in permutations(g['observation_ids']):
            reordered=c.group(order)
            require(reordered==g and c.group_target(reordered)==target, 'Group changed under reordering')
            permutation_checks+=1
    validate_splits(c,{oid:'unassigned' for oid in c.by_id})
    return {'observations':len(c.by_id),'source_rgb_images':len(records),'appearance_sessions':len(t['sessions']),
            'source_camera_count':len(base['cameras']),'sparse_stream_histories':len(c.stream_ids),
            'retained_samples_per_stream':sorted({len(c.history(s)) for s in c.stream_ids}),
            'world_samples':len(t['world_samples']),'view_truth_sets':len(t['views']),
            'unique_3d_joint_labels_referenced':count3d,'unique_2d_projection_labels_referenced':count2d,
            'first_surface_queries_referenced':len(checked_queries),'groups':len(groups),
            'groups_by_view_count':dict(sorted(Counter(str(len(g['observation_ids'])) for g in groups).items())),
            'group_permutation_checks':permutation_checks,'input_records_materialized':len(records),
            'original_bytes_rechecked':len(a.hashes),'source_performances':len(provenance['recordings']),
            'leakage_groups':1,'assigned_training_splits':0}


def verify_output(root: Path, *, write_report: bool) -> dict:
    a=load_accepted(root);c=load_catalog(root)
    stats=verify_catalog(c,a)
    exp=strict(safe(root,WORK+'/selections.json').read_bytes())
    require(exp==examples(c),'Stored selection/history plan changed')
    from dm55_review import render_page
    page=render_page(c,a.store,exp)
    require(safe(root,VIEW+'/index.html').read_bytes()==page,'Review page disagrees with catalog')
    js=Path(__file__).with_name('review.js').read_bytes()
    require(safe(root,VIEW+'/review.js').read_bytes()==js,'Review script changed')
    a.store.recheck_all()
    result={'schema':'dancemotion.observation_index_result.v1','status':'OBSERVATION_INDEX_VERIFIED',
            'counts':stats,'input_profile':c.observations['input_profile'],
            'source_hashes_unchanged':True,'truth_is_referenced_not_recomputed':True,
            'model_inputs_contain_calibration_or_actor_truth':False,
            'new_rgb_images':0,'simulation_steps':0,'blender_executions':0,'model_training_performed':False,
            'moving_camera_execution':False,'multi_room_execution':False,'asynchronous_alignment_tested':False,
            'scope':'Synchronized observation selection and source-reference integrity; not learned fusion.',
            'limitations':['The real source has four stationary cameras, one room and three sparse timestamps.',
                           'Three appearance sessions are alternatives, not twelve independent cameras.',
                           'Same-scene/time grouping uses privileged sampler metadata; it is not learned association.',
                           'Exact clock values are an explicitly permitted ideal synchronization input.',
                           'First-surface ownership is not anatomical visibility or image observability.',
                           'Python role separation is an API contract, not filesystem/process isolation.',
                           'All variants share one conservative lineage group; no train/validation split is assigned.',
                           'Prior geometric/native qualification is inherited by immutable hashes, not rerun.'],
            'output_sha256':{rel:file_hash(safe(root,rel)) for rel in
                [WORK+'/observations.json',WORK+'/supervision.json',WORK+'/artifacts.json',WORK+'/selections.json',
                 VIEW+'/index.html',VIEW+'/review.js']}}
    if write_report:publish(safe(root,WORK+'/report.json',exists=False),result)
    print('OBSERVATION_INDEX_VERIFIED',flush=True)
    print('Observations: {observations} | Streams: {sparse_stream_histories} | Synchronous subsets: {groups}'.format(**stats),flush=True)
    print('World samples: {world_samples} | View truth sets: {view_truth_sets} | First-surface references: {first_surface_queries_referenced}'.format(**stats),flush=True)
    print('No images rendered, no geometry recomputed, no model trained.',flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    p.add_argument('--check-only',action='store_true');a=p.parse_args()
    verify_output(Path(a.project).expanduser().resolve(),write_report=not a.check_only)
if __name__=='__main__':main()
