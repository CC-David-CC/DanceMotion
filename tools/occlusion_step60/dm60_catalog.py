"""Add one new view stream while retaining complete targets and fixed-view masks."""
from __future__ import annotations
import copy, itertools
from dm60_common import *


def catalog(root, data, modules):
    io = modules['dm55_io']; Cat = modules['dm55_catalog'].Catalog
    prior = Cat(read(root, PRIOR+'/observations.json'), read(root, PRIOR+'/supervision.json'),
                read(root, PRIOR+'/artifacts.json')['items'])
    truth, obs, assets = copy.deepcopy(prior.supervision), copy.deepcopy(prior.observations), copy.deepcopy(prior.assets)
    truth['world_samples'] = {k:v for k,v in truth['world_samples'].items() if v['source_frame'] in FRAMES}
    truth['views'] = {k:v for k,v in truth['views'].items() if v['world_sample_id'] in truth['world_samples']
                      and v['source_camera_id'].startswith('room_')}
    truth['bindings'] = {k:v for k,v in truth['bindings'].items() if v['view_id'] in truth['views']}
    obs['items'] = [o for o in obs['items'] if o['id'] in truth['bindings']]
    require(len(obs['items']) == 12, 'Expected twelve original fixed observations')
    old_obs = copy.deepcopy(obs['items'])
    require(len(truth['sessions']) == 1, 'Mixed appearance sessions')
    session = next(iter(truth['sessions'])); stream = io.object_id('stream', [session, CAMERA])
    byframe = {w['source_frame']: wid for wid,w in truth['world_samples'].items()}
    def ref(rel, pointer='', kind='supervision_source'):
        h = sha(safe(root, rel)); aid = io.object_id('asset', [rel, h])
        assets[aid] = {'path': rel, 'sha256': h, 'kind': kind}
        return {'asset_id': aid, 'pointer': pointer}
    annrel = 'data/'+CAPTURE+'/annotations.json'; ann = read(root, annrel)
    require(ann['selected_source_frames'] == list(FRAMES) and ann['camera_order'] == [CAMERA], 'Unexpected native grid')
    for i, im in enumerate(ann['images']):
        f = im['source_frame']; wid = byframe[f]; world = truth['world_samples'][wid]
        require(im['time_seconds'] == world['timestamp_s'] and im['camera_id'] == CAMERA, 'Detached image clock/camera')
        source_truth = data['frames'][f]['truth']
        modules['capture_core'].verify_frame_truth(ann['frames'][i], source_truth)
        vid = io.object_id('view', [wid, CAMERA]); oid = io.object_id('obs', [stream, im['time_seconds'], im['file']['sha256']])
        ev = WORK + f'/evidence_{f:06d}.json'; prefix = '/views/'+vid.replace('~','~0').replace('/','~1')
        truth['views'][vid] = {'world_sample_id': wid, 'source_camera_id': CAMERA,
             'camera_sample_ref': ref(annrel, f'/camera_samples/{f}/{CAMERA}'),
             'projected_labels_ref': ref(annrel, f'/images/{i}/people'),
             'surface_measurement_status': 'measured_first_surface',
             'surface_queries_ref': ref(ev, prefix+'/joint_queries'), 'surface_query_indices': list(range(64)),
             'surface_exposure_ref': ref(ev, prefix), 'surface_probe_plan_ref': ref(PRIOR+'/surface_plan.json'),
             'complete_pose_target_ref': copy.deepcopy(world['joint_truth_ref']),
             'completion_target_origin': 'simulator_truth_not_prediction',
             'joint_visibility_status': 'not_established_by_surface_exposure'}
        truth['bindings'][oid] = {'view_id': vid, 'appearance_session_id': session}
        obs['items'].append({'id': oid, 'stream_id': stream, 'timestamp_s': im['time_seconds'],
                            'width': im['file']['width'], 'height': im['file']['height'],
                            'image_asset_id': ref(im['path'], kind='rgb_image')['asset_id']})
    obs['items'].sort(key=lambda o:o['id'])
    truth['source_acceptance']['cross_person_capture'] = ref('data/'+CAPTURE+'/report.json')
    truth['source_acceptance']['cross_person_measurements'] = ref(WORK+'/measurements.json')
    result = Cat(obs, truth, assets)
    require(all(result.by_id[o['id']] == o for o in old_obs), 'Reused observation changed')
    for oid in (o['id'] for o in old_obs):
        require(result.supervised(oid) == prior.supervised(oid), 'Reused view supervision changed')
    return result


def check_reader(root, cat, data, modules):
    io = modules['dm55_io']; store = io.Store(root, cat.assets)
    supervisor = modules['dm59_supervision'].Supervisor(cat, store, data['material_plan'])
    require(len(cat.by_id) == 15 and len(cat.stream_ids) == 5, 'Wrong catalog scope')
    require(len(cat.supervision['world_samples']) == 3, 'Wrong world targets')
    fields = {'observation_token','stream_token','timestamp_s','width','height','png_bytes'}
    groups = cat.all_groups(budget=100); require(len(groups)==93, 'Incomplete camera subsets')
    permutations = 0
    for group in groups:
        for ids in itertools.permutations(group['observation_ids']):
            require(cat.group(ids)==group, 'Camera order changes group'); permutations += 1
    reader = modules['dm56_temporal'].TemporalReader(cat,store)
    for f in FRAMES:
        t = data['frames'][f]['truth']['time_seconds']
        ids = [o for o,r in cat.by_id.items() if r['timestamp_s']==t]
        packet = reader.advance(t,ids)
        require(len(packet.new_observations)==5, 'Wrong temporal membership')
        for inp in packet.new_observations:
            require(set(inp.__dataclass_fields__)==fields, 'Privileged information in image input')
        bycam = {cat.supervised(o)['view']['source_camera_id']:o for o in ids}
        wid = data['frames'][f]['world_id']; full = supervisor.coverage(ids)
        require(not any(supervisor.coverage([],world_sample_id=wid)['sample_witnesses'].values()), 'Empty selection invents evidence')
        for size in range(1,6):
            for selected in itertools.combinations(ids,size):
                union = supervisor.coverage(selected)
                for sid, ws in union['sample_witnesses'].items():
                    require(ws==sorted(set(full['sample_witnesses'][sid])&set(selected)), 'Incorrect coverage provenance')
        for w in recipe()['witnesses']:
            sid = w['sample_id']; new = bycam[CAMERA]; donor = bycam[w['fixed_donor']]
            own = supervisor.coverage([new]); duo = supervisor.coverage([new, donor])
            require(own['sample_witnesses'][sid] == ([] if f==FRAMES[1] else [new]), 'New camera falsely sees through a dancer')
            require(donor in duo['sample_witnesses'][sid], 'Complementary exposure absent')
            require(supervisor.target(new)['complete_pose'] == supervisor.target(donor)['complete_pose'], 'Camera selection changes complete pose')
    return {'observations':15,'streams':5,'world_samples':3,'camera_subsets':93,'order_permutations':permutations,
            'joint_projections':960,'new_joint_projections':192,'new_surface_queries':2484,
            'new_images':3,'reused_fixed_images':12,'complete_targets_retained':True,
            'image_input_boundary_unchanged':True,'learned_fusion':False}
