"""Add one new view stream while retaining complete targets and fixed-view masks."""
from __future__ import annotations
import copy, itertools
from dm62_common import *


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
    require(len(obs['items']) == len(FRAMES)*4, 'Expected unchanged fixed observations')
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
    truth['source_acceptance']['framing_capture'] = ref('data/'+CAPTURE+'/report.json')
    truth['source_acceptance']['framing_measurements'] = ref(WORK+'/measurements.json')
    result = Cat(obs, truth, assets)
    require(all(result.by_id[o['id']] == o for o in old_obs), 'Reused observation changed')
    for oid in (o['id'] for o in old_obs):
        require(result.supervised(oid) == prior.supervised(oid), 'Reused view supervision changed')
    return result



def check_reader(root,cat,data,modules,measurements):
    io=modules['dm55_io'];store=io.Store(root,cat.assets);sup=modules['dm59_supervision'].Supervisor(cat,store,data['material_plan'])
    n=len(FRAMES);require(len(cat.by_id)==n*5 and len(cat.stream_ids)==5,'Wrong camera catalog')
    require(len(cat.supervision['world_samples'])==n,'Wrong world count');groups=cat.all_groups(budget=n*31)
    require(len(groups)==n*31,'Incomplete subsets');permutations=0
    for group in groups:
        for ids in itertools.permutations(group['observation_ids']):
            require(cat.group(ids)==group,'Camera order changed truth');permutations+=1
    reader=modules['dm56_temporal'].TemporalReader(cat,store);trace=[];domains={r['source_frame']:r['domain'] for r in measurements['framing']}
    for f in FRAMES:
        t=data['frames'][f]['truth']['time_seconds'];wid=data['frames'][f]['world_id'];ids=[oid for oid,r in cat.by_id.items() if r['timestamp_s']==t]
        bycam={cat.supervised(oid)['view']['source_camera_id']:oid for oid in ids};current=reader.advance(t,ids)
        require(len(current.new_observations)==5,'A looking-away image was discarded as a dropout')
        for inp in current.new_observations:
            require(set(inp.__dataclass_fields__)=={'observation_token','stream_token','timestamp_s','width','height','png_bytes'},'Truth leaked into image input')
        new=bycam[CAMERA];complete=sup.target(new)['complete_pose']
        require(complete==data['frames'][f]['truth']['people'],'Hidden or out-of-frame complete targets lost')
        for oid in ids:require(sup.target(oid)['complete_pose']==complete,'View selection changed world truth')
        full=sup.coverage(ids);alone=sup.coverage([new]);none=sup.coverage([],world_sample_id=wid)
        require(not any(none['sample_witnesses'].values()),'Empty selection invents evidence')
        for size in range(1,6):
            for selected in itertools.combinations(ids,size):
                union=sup.coverage(selected)
                require(all(ws==sorted(set(full['sample_witnesses'][s])&set(selected)) for s,ws in union['sample_witnesses'].items()),'Incorrect exposure contributors')
        target=sup.target(new);samples=target['view_evidence']['surface_samples'];domain=domains[f]
        if domain['relation']=='outside':
            require(not any(alone['sample_witnesses'].values()),'Empty-body view supplies direct body exposure')
            require(all(x['state']=='outside_camera_domain' and x['domain_status']=='outside_image' for x in samples.values()),'Out-of-frame was mislabeled obstruction')
        else:require(any(alone['sample_witnesses'].values()),'Intended body view supplies no exposed surface samples')
        labels=store.resolve(cat.supervised(new)['view']['projected_labels_ref'])
        require(len(labels)==2 and sum(len(p['joints']) for p in labels)==64,'Dropped out-of-frame joint labels')
        expected=modules['capture_core'].expected_image_people(data['frames'][f]['truth'],target['camera_supervision'])
        modules['capture_core'].verify_image_people(labels,expected)
        trace.append({'source_frame':f,'timestamp_s':t,'world_sample_id':wid,'new_observation_ids':sorted(ids),
                      'framing_observation_id':new,'current_view_count':5,'framing_relation':domain['relation'],
                      'framing_view_exposed_samples':sum(bool(ws) for ws in alone['sample_witnesses'].values()),
                      'all_view_exposed_samples':sum(bool(ws) for ws in full['sample_witnesses'].values()),
                      'empty_selection_exposed_samples':0})
    return {'images':n*5,'new_images':n,'reused_fixed_images':n*4,'streams':5,'world_samples':n,'joint_projection_records':n*5*64,
            'new_joint_queries':n*64,'new_surface_queries':n*len(data['material_plan']['samples']),
            'camera_subsets':len(groups),'order_permutations':permutations,'temporal_ticks':n,
            'empty_body_view_is_delivered':True,'complete_targets_retained':True,'image_input_boundary_unchanged':True,
            'learned_inference':False},trace
