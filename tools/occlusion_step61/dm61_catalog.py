"""Reference-composed observations, unchanged readers, and measured witness histories."""
from __future__ import annotations
import copy
import itertools
from dm61_common import *


def joined_catalog(root, data, modules):
    io = modules['dm55_io']
    Cat = modules['dm55_catalog'].Catalog
    prior, smoke = data['prior_catalog'], data['smoke_catalog']
    truth, obs, assets = copy.deepcopy(prior.supervision), copy.deepcopy(prior.observations), copy.deepcopy(prior.assets)
    truth['views'] = {k: v for k, v in truth['views'].items() if v['source_camera_id'] in FIXED}
    truth['bindings'] = {k: v for k, v in truth['bindings'].items() if v['view_id'] in truth['views']}
    rows = {o['id']: o for o in obs['items'] if o['id'] in truth['bindings']}
    require(len(rows) == 100, 'Exactly 100 accepted fixed observations required')
    for field in ('episodes', 'sessions'):
        require(truth[field] == smoke.supervision[field], 'Different scene/appearance: ' + field)
    for wid, world in smoke.supervision['world_samples'].items():
        require(truth['world_samples'].get(wid) == world, 'Smoke world target changed')
    for aid, asset in smoke.assets.items():
        require(aid not in assets or assets[aid] == asset, 'Conflicting artifact')
        assets[aid] = copy.deepcopy(asset)
    for oid, row in smoke.by_id.items():
        b = smoke.supervision['bindings'][oid]; vid = b['view_id']; v = smoke.supervision['views'][vid]
        if oid in rows:
            require(rows[oid] == row and truth['bindings'][oid] == b and truth['views'][vid] == v, 'Accepted fixed view changed')
        else:
            require(v['source_camera_id'] == CAMERA and vid not in truth['views'], 'Unexpected smoke stream')
            rows[oid] = copy.deepcopy(row); truth['bindings'][oid] = copy.deepcopy(b); truth['views'][vid] = copy.deepcopy(v)
    require(len(rows) == 103, 'Exactly 103 observations must be reused')
    require(len(truth['sessions']) == 1 and len(truth['world_samples']) == 25, 'Wrong scene/time scope')
    session = next(iter(truth['sessions'])); stream = io.object_id('stream', [session, CAMERA])
    byframe = {w['source_frame']: wid for wid, w in truth['world_samples'].items()}

    def ref(rel, pointer='', kind='supervision_source'):
        h = sha(safe(root, rel)); aid = io.object_id('asset', [rel, h])
        value = {'path': rel, 'sha256': h, 'kind': kind}
        require(aid not in assets or assets[aid] == value, 'Artifact conflict')
        assets[aid] = value
        return {'asset_id': aid, 'pointer': pointer}

    rel = 'data/' + CAPTURE + '/annotations.json'; ann = read(root, rel)
    require(ann['selected_source_frames'] == list(MISSING_FRAMES) and ann['camera_order'] == [CAMERA], 'Unexpected missing partition')
    require(len(ann['images']) == len(ann['frames']) == 22, 'Wrong missing-image count')
    for index, (frame, image) in enumerate(zip(ann['frames'], ann['images'])):
        f = MISSING_FRAMES[index]; world = truth['world_samples'][byframe[f]]
        require(frame['source_frame'] == image['source_frame'] == f and image['camera_id'] == CAMERA, 'Image/frame reorder')
        require(image['time_seconds'] == world['timestamp_s'], 'Timestamp changed')
        modules['capture_core'].verify_frame_truth(frame, data['frames'][f]['truth'])
        vid = io.object_id('view', [byframe[f], CAMERA]); oid = io.object_id('obs', [stream, image['time_seconds'], image['file']['sha256']])
        require(oid not in rows and vid not in truth['views'], 'New image overlaps reused observation')
        ev = WORK + f'/evidence_{f:06d}.json'; ptr = '/views/' + vid.replace('~', '~0').replace('/', '~1')
        truth['views'][vid] = {'world_sample_id': byframe[f], 'source_camera_id': CAMERA,
            'camera_sample_ref': ref(rel, f'/camera_samples/{f}/{CAMERA}'),
            'projected_labels_ref': ref(rel, f'/images/{index}/people'),
            'surface_measurement_status': 'measured_first_surface', 'surface_queries_ref': ref(ev, ptr + '/joint_queries'),
            'surface_query_indices': list(range(64)), 'surface_exposure_ref': ref(ev, ptr),
            'surface_probe_plan_ref': ref('data/occlusion_step59/surface_plan.json'),
            'complete_pose_target_ref': copy.deepcopy(world['joint_truth_ref']),
            'completion_target_origin': 'simulator_truth_not_prediction',
            'joint_visibility_status': 'not_established_by_surface_exposure'}
        truth['bindings'][oid] = {'view_id': vid, 'appearance_session_id': session}
        rows[oid] = {'id': oid, 'stream_id': stream, 'timestamp_s': image['time_seconds'],
                     'width': image['file']['width'], 'height': image['file']['height'],
                     'image_asset_id': ref(image['path'], kind='rgb_image')['asset_id']}
    obs['items'] = [rows[oid] for oid in sorted(rows)]
    truth['source_acceptance']['occlusion_smoke_report'] = ref('data/occlusion_step60/report.json')
    truth['source_acceptance']['occlusion_sequence_capture'] = ref('data/' + CAPTURE + '/report.json')
    truth['source_acceptance']['occlusion_sequence_measurements'] = ref(WORK + '/measurements.json')
    return Cat(obs, truth, assets)


def summarize_timeline(rows, design):
    """Sampled runs and adjacent-sample change brackets, never interpolated events."""
    require([r['source_frame'] for r in rows] == list(FRAMES), 'Incomplete timeline')
    ids = [w['sample_id'] for w in design['witnesses']]
    require(len(ids) == len(set(ids)) == 4, 'Witness identity changed')
    states = {'exposed_sample', 'occluded_same_part', 'occluded_same_dancer', 'occluded_other_dancer',
              'occluded_environment', 'outside_camera_domain', 'boundary_unresolved'}
    last = -math.inf
    for row in rows:
        require(type(row['time_seconds']) in (float, int) and math.isfinite(row['time_seconds']) and row['time_seconds'] > last,
                'Invalid timeline clock')
        last = row['time_seconds']
        require(set(row['witnesses']) == set(ids), 'Witness substitution or missing sample')
        require(all(w['state'] in states for w in row['witnesses'].values()), 'Unknown measured state')
    summaries = []
    for sid in ids:
        runs, changes = [], []
        for index, row in enumerate(rows):
            item = row['witnesses'][sid]
            signature = (item['state'], item['blocking_owner'])
            if index == 0 or signature != previous:
                runs.append({'state': item['state'], 'blocking_owner': item['blocking_owner'],
                             'first_sample_index': index, 'last_sample_index': index,
                             'first_source_frame': row['source_frame'], 'last_source_frame': row['source_frame'],
                             'first_time_s': row['time_seconds'], 'last_time_s': row['time_seconds'], 'sample_count': 1})
                if index:
                    before = rows[index-1]
                    changes.append({'previous_source_frame': before['source_frame'], 'current_source_frame': row['source_frame'],
                                    'previous_time_s': before['time_seconds'], 'current_time_s': row['time_seconds'],
                                    'from_state': previous[0], 'to_state': signature[0],
                                    'from_blocking_owner': previous[1], 'to_blocking_owner': signature[1],
                                    'exact_transition_time_s': None})
            else:
                runs[-1].update({'last_sample_index': index, 'last_source_frame': row['source_frame'],
                                 'last_time_s': row['time_seconds'], 'sample_count': runs[-1]['sample_count']+1})
            previous = signature
        summaries.append({'sample_id': sid, 'sampled_runs': runs, 'adjacent_sample_changes': changes,
                          'unsupported_in_all_five_frames': [r['source_frame'] for r in rows
                              if not r['witnesses'][sid]['supporting_observation_ids']]})
    return {'schema': 'dancemotion.sampled_witness_timeline.v1', 'samples': rows, 'witnesses': summaries,
            'scope': 'Labels at saved samples; a change lies somewhere between observations, possibly with additional unsampled changes.',
            'interpolation': 'none', 'exact_transition_times_measured': False, 'learned_tracking': False}


def witness_timeline(root, cat, data, modules):
    io = modules['dm55_io']; store = io.Store(root, cat.assets)
    sup = modules['dm59_supervision'].Supervisor(cat, store, data['material_plan'])
    rows = []; smoke_new = {}; smoke_fixed = {}
    for f in FRAMES:
        world_id = data['frames'][f]['world_id']; t = data['frames'][f]['truth']['time_seconds']
        ids = [oid for oid, row in cat.by_id.items() if row['timestamp_s'] == t]
        records = {cat.supervised(oid)['view']['source_camera_id']: store.resolve(cat.supervised(oid)['view']['surface_exposure_ref']) for oid in ids}
        all_coverage = sup.coverage(ids)
        require(all_coverage['world_sample_id'] == world_id and set(records) == set(FIXED) | {CAMERA}, 'Timeline camera/world mismatch')
        byoid = {oid: cat.supervised(oid)['view']['source_camera_id'] for oid in ids}
        row = {'source_frame': f, 'time_seconds': t, 'world_sample_id': world_id, 'witnesses': {}}
        for w in data['design']['witnesses']:
            sid = w['sample_id']; item = records[CAMERA]['surface_samples'][sid]; hit = item['hit']
            contrib = all_coverage['sample_witnesses'][sid]
            row['witnesses'][sid] = {'state': item['state'],
                'blocking_owner': hit['owner_id'] if item['state'].startswith('occluded_') and hit else None,
                'hit_object_name': hit.get('object_name') if hit else None,
                'distance_before_target_m': hit.get('distance_before_target_m') if hit else None,
                'fixed_donor': w['fixed_donor'], 'fixed_donor_state': records[w['fixed_donor']]['surface_samples'][sid]['state'],
                'supporting_observation_ids': contrib, 'supporting_cameras': sorted(byoid[o] for o in contrib)}
        rows.append(row)
        if f in REUSED_FRAMES:
            smoke_new[f] = records[CAMERA]['surface_samples']
            smoke_fixed[f] = {c: records[c]['surface_samples'] for c in FIXED}
    # Keep the accepted three-sample requirement; no forced intermediate labels.
    modules['dm60_plan'].validate_transition(smoke_new, smoke_fixed, data['design'])
    return summarize_timeline(rows, data['design'])


def check_catalog(root, cat, data, modules):
    require(len(cat.by_id) == 125 and len(cat.stream_ids) == 5 and len(cat.supervision['world_samples']) == 25, 'Incomplete sequence')
    require(cat.supervision['world_samples'] == data['prior_catalog'].supervision['world_samples'], 'World targets changed')
    reused = set()
    for old in (data['prior_catalog'], data['smoke_catalog']):
        for oid, row in old.by_id.items():
            if old.supervised(oid)['view']['source_camera_id'] not in (*FIXED, CAMERA): continue
            require(cat.by_id.get(oid) == row and cat.supervised(oid) == old.supervised(oid), 'Reused observation/supervision changed')
            reused.add(oid)
    require(len(reused) == 103, 'Wrong reused-observation union')
    io = modules['dm55_io']; store = io.Store(root, cat.assets)
    supervisor = modules['dm59_supervision'].Supervisor(cat, store, data['material_plan'])
    groups = cat.all_groups(budget=800); require(len(groups) == 775, 'Wrong subset inventory')
    permutations = 0
    for group in groups:
        for ids in itertools.permutations(group['observation_ids']):
            require(cat.group(ids) == group, 'Input order changed association')
            permutations += 1
    # The truth and exposure references must bind to the same original pose and calibrated view.
    for oid, row in cat.by_id.items():
        s = cat.supervised(oid); v = s['view']; target = supervisor.target(oid)
        require(target['view_evidence']['observation_id'] == oid and target['view_evidence']['camera_id'] == v['source_camera_id'], 'Cross-view exposure')
        require(v['completion_target_origin'] == 'simulator_truth_not_prediction' and
                v['joint_visibility_status'] == 'not_established_by_surface_exposure', 'Invented observation claim')
        require(target['complete_pose'] == data['frames'][s['world_sample']['source_frame']]['truth']['people'], 'Hidden target changed')
        require(store.resolve(v['surface_probe_plan_ref']) == data['material_plan'], 'Material plan changed')
        for inp in cat.inputs(store, [oid]):
            require(set(inp.__dataclass_fields__) == {'observation_token','stream_token','timestamp_s','width','height','png_bytes'}, 'Privileged field leaked')
    for f in FRAMES:
        t = data['frames'][f]['truth']['time_seconds']; wid = data['frames'][f]['world_id']
        ids = [oid for oid,r in cat.by_id.items() if r['timestamp_s'] == t]
        full = supervisor.coverage(ids)
        require(not any(supervisor.coverage([], world_sample_id=wid)['sample_witnesses'].values()), 'Empty views invent exposure')
        for size in range(1,6):
            for selected in itertools.combinations(ids, size):
                result = supervisor.coverage(selected)
                require(all(ws == sorted(set(full['sample_witnesses'][sid]) & set(selected))
                            for sid,ws in result['sample_witnesses'].items()), 'Wrong selected-view contributors')
    names = {r['stream_id']: cat.supervised(oid)['view']['source_camera_id'] for oid,r in cat.by_id.items()}
    traces = []
    specs = [('all', 'All five views', list(cat.stream_ids)),
             ('occlusion', 'Occlusion view only', [s for s,n in names.items() if n == CAMERA]),
             ('fixed', 'Four original fixed views', [s for s,n in names.items() if n in FIXED])]
    temporal = modules['dm56_temporal']
    for ident, label, streams in specs:
        trace = temporal.replay(cat, store, temporal.fixed_events(cat, streams))
        require(len(trace) == 25, 'Temporal sequence length changed')
        for packet in trace:
            require(len(packet['new_observation_ids']) == len(streams), 'Current view membership changed')
            for h in packet['histories']:
                expected = [oid for oid in cat.history(h['stream_token']) if cat.by_id[oid]['timestamp_s'] <= packet['timestamp_s']][-8:]
                require(h['observation_ids'] == expected and h['newest_age_s'] == 0, 'Noncausal history')
        traces.append({'id': ident, 'label': label, 'stream_ids': streams, 'packets': trace})
    return ({'images':125,'streams':5,'world_samples':25,'reused_images':103,'new_images':22,
             'joint_projections':8000,'surface_queries_referenced':103500,
             'new_joint_queries':1408,'new_surface_queries':18216,'reused_joint_queries':6592,'reused_surface_queries':85284,
             'camera_subsets':775,'order_permutations':permutations,'empty_selections':25,'temporal_reader_ticks':75,
             'persistent_witnesses':4,'presentation_fps':25,'presentation_duration_seconds':1.0,
             'image_input_boundary_unchanged':True,'complete_targets_retained':True,'learned_fusion':False},
            {'schema':'dancemotion.step61.reader_trace.v1','scenarios':traces})
