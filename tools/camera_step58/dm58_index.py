"""Reference composition over captures; never synthesize an image or a native witness."""
from __future__ import annotations
import copy, itertools
from dm58_common import *


def load_catalog(root, folder, modules):
    Catalog = modules['dm55_catalog'].Catalog
    registry = read(root, folder+'/artifacts.json')
    require(set(registry)=={'schema','items'} and registry['schema']=='dancemotion.artifact_registry.v1', 'Bad registry')
    return Catalog(read(root, folder+'/observations.json'), read(root, folder+'/supervision.json'), registry['items'])


def joined_catalog(root, modules):
    """References retain original IDs, images, 3D truth and per-time calibration."""
    fixed = load_catalog(root, 'data/observations_step56', modules)
    smoke = load_catalog(root, 'data/camera_step57', modules)
    core = modules['capture_core']; io = modules['dm55_io']; Catalog = modules['dm55_catalog'].Catalog
    rel = 'data/'+CAPTURE+'/annotations.json'; extra = read(root, rel)
    require(extra['schema'] == modules['capture_cameras'].CAPTURE_SCHEMA, 'Missing sampled-camera schema')
    require(extra['selected_source_frames'] == list(MISSING_FRAMES), 'Wrong missing-frame partition')
    require(extra['camera_order'] == [CAMERA], 'Wrong new camera inventory')
    require(extra['camera_request_file'] == REQUEST and extra['schedule_file'] == SCHEDULE, 'Wrong capture request binding')
    require(extra['input_sha256'].get(REQUEST) == sha(safe(root, REQUEST)), 'Camera trajectory changed')
    require(extra['input_sha256'].get(SCHEDULE) == sha(safe(root, SCHEDULE)), 'Work selection changed')
    require(len(extra['frames']) == len(extra['images']) == 22, 'Missing/extra new captures')
    require(extra['capture_schedule']['presentation_fps'] is None, 'Sparse work batch is not a regular video')
    require(fixed.supervision['episodes'] == smoke.supervision['episodes'], 'Changed world episode')
    require(fixed.supervision['sessions'] == smoke.supervision['sessions'], 'Changed appearance session')
    rows = copy.deepcopy(fixed.by_id); truth = copy.deepcopy(fixed.supervision); assets = copy.deepcopy(fixed.assets)
    for aid, asset in smoke.assets.items():
        require(aid not in assets or assets[aid] == asset, 'Conflicting artifact reference')
        assets[aid] = copy.deepcopy(asset)
    for wid, world in smoke.supervision['world_samples'].items():
        require(truth['world_samples'].get(wid) == world, 'Smoke reinterpreted the world')
    for oid, row in smoke.by_id.items():
        b = smoke.supervision['bindings'][oid]; vid = b['view_id']; v = smoke.supervision['views'][vid]
        if oid in rows:
            require(rows[oid] == row and truth['bindings'][oid] == b and truth['views'][vid] == v,
                    'Reused fixed observation changed')
        else:
            require(v['source_camera_id'] == CAMERA, 'Unexpected smoke camera')
            require(vid not in truth['views'], 'Duplicate view at one time')
            rows[oid] = copy.deepcopy(row); truth['bindings'][oid] = copy.deepcopy(b); truth['views'][vid] = copy.deepcopy(v)
    require(len(rows) == 103, 'Expected 100 fixed and 3 accepted mobile images')
    byframe = {v['source_frame']: wid for wid,v in truth['world_samples'].items()}
    require(sorted(byframe) == list(FRAMES), 'Wrong world sample clock')
    session = next(iter(truth['sessions'])); require(len(truth['sessions']) == 1, 'Expected one appearance')
    sid = io.object_id('stream', [session, CAMERA])
    def ref(path, pointer=''):
        h = sha(safe(root, path)); aid = io.object_id('asset',[path,h])
        value = {'path':path, 'sha256':h, 'kind':'rgb_image' if path.endswith('.png') else 'supervision_source'}
        require(aid not in assets or assets[aid] == value, 'Artifact ID conflict')
        assets[aid] = value
        return {'asset_id':aid, 'pointer':pointer}
    store = io.Store(root, assets)
    seen = set()
    for i, (frame, image) in enumerate(zip(extra['frames'], extra['images'])):
        f = frame['source_frame']
        require(f == MISSING_FRAMES[i] and f not in seen, 'New samples reordered/duplicated')
        seen.add(f); wid = byframe[f]; w = truth['world_samples'][wid]
        original = store.resolve(w['joint_truth_ref'])
        core.verify_frame_truth(frame, {'source_frame':f, 'source_sample_index':f-1,
            'time_seconds':w['timestamp_s'], 'nominal_time_seconds':(f-1)/100, 'people':original})
        require(image['camera_id']==CAMERA and image['source_frame']==f and image['time_seconds']==w['timestamp_s'],
                'Wrong image/time/camera association')
        require(image['path'] == core.image_relative(CAPTURE, CAMERA, f, camera_order=[CAMERA]), 'Foreign image path')
        require(core.png_info(safe(root,image['path']),[1280,720]) == image['file'], 'New image bytes/dimensions changed')
        cal = extra['camera_samples'][str(f)][CAMERA]
        core.verify_image_people(image['people'],core.expected_image_people(frame,cal))
        vid = io.object_id('view',[wid,CAMERA]); oid = io.object_id('obs',[sid,image['time_seconds'],image['file']['sha256']])
        require(vid not in truth['views'] and oid not in rows, 'New batch overlaps accepted capture')
        truth['views'][vid] = {'world_sample_id':wid, 'source_camera_id':CAMERA,
            'camera_sample_ref':ref(rel,f'/camera_samples/{f}/{CAMERA}'),
            'projected_labels_ref':ref(rel,f'/images/{i}/people'), 'surface_queries_ref':None,
            'surface_query_indices':[], 'surface_measurement_status':'not_measured'}
        truth['bindings'][oid] = {'view_id':vid,'appearance_session_id':session}
        rows[oid] = {'id':oid,'stream_id':sid,'timestamp_s':image['time_seconds'],
                    'width':image['file']['width'],'height':image['file']['height'],
                    'image_asset_id':ref(image['path'])['asset_id']}
    truth['source_acceptance']['moving_smoke_report'] = ref('data/camera_step57/report.json')
    truth['source_acceptance']['moving_missing_report'] = ref('data/'+CAPTURE+'/report.json')
    observations = copy.deepcopy(fixed.observations); observations['items'] = [rows[k] for k in sorted(rows)]
    return Catalog(observations,truth,assets)


def check_catalog(root, c, modules):
    io=modules['dm55_io']; temporal=modules['dm56_temporal']; store=io.Store(root,c.assets)
    require(len(c.by_id)==125 and len(c.stream_ids)==5 and len(c.supervision['world_samples'])==25, 'Incomplete 5-by-25 grid')
    fixed=load_catalog(root,'data/observations_step56',modules)
    smoke=load_catalog(root,'data/camera_step57',modules)
    require(c.supervision['world_samples']==fixed.supervision['world_samples'], 'World targets changed')
    for old in (fixed,smoke):
        for oid,row in old.by_id.items():
            require(c.by_id.get(oid)==row and c.supervised(oid)==old.supervised(oid), 'Accepted observation/supervision changed')
    groups=c.all_groups(budget=800); require(len(groups)==775,'Incomplete subsets')
    permutations=0
    for group in groups:
        expected=c.group_target(group)
        for ids in itertools.permutations(group['observation_ids']):
            g=c.group(ids)
            require(g==group and c.group_target(g)==expected, 'Input order changed target')
            permutations+=1
    for sid in c.stream_ids: require(len(c.history(sid))==25,'Missing stream history')
    names={row['stream_id']:c.supervised(oid)['view']['source_camera_id'] for oid,row in c.by_id.items()}
    mobile=[s for s,n in names.items() if n==CAMERA];require(len(mobile)==1,'Mobile identity changed')
    specs=[('all_views','All five views',list(c.stream_ids)),('moving_only','Moving camera only',mobile),
           ('fixed_only','Four original fixed views',[s for s in c.stream_ids if s not in mobile])]
    traces=[]
    for ident,label,streams in specs:
        events=temporal.fixed_events(c,streams)
        trace=temporal.replay(c,store,events)
        require(len(trace)==25 and all(len(x['new_observation_ids'])==len(streams) for x in trace), 'Temporal coverage mismatch')
        for i,packet in enumerate(trace):
            for h in packet['histories']:
                want=[oid for oid in c.history(h['stream_token']) if c.by_id[oid]['timestamp_s']<=packet['timestamp_s']][-8:]
                require(h['observation_ids']==want and h['newest_age_s']==0,'Noncausal or stale history')
        traces.append({'id':ident,'label':label,'stream_ids':streams,'packets':trace})
    fields={'observation_token','stream_token','timestamp_s','width','height','png_bytes'}
    for r in c.inputs(store,c.by_id): require(set(r.__dataclass_fields__)==fields, 'Privileged input leak')
    mobile_matrices=[]
    for oid in c.history(mobile[0]):
        view=c.supervised(oid)['view'];cal=store.resolve(view['camera_sample_ref'])
        require(view['surface_measurement_status']=='not_measured' and view['surface_queries_ref'] is None and view['surface_query_indices']==[], 'Invented visibility')
        mobile_matrices.append(cal['native_signature']['matrix_world'])
    require(all(m==mobile_matrices[0] for m in mobile_matrices[:5]), 'Initial camera hold changed')
    require(all(m==mobile_matrices[-1] for m in mobile_matrices[20:]), 'Final camera hold changed')
    require(mobile_matrices[0]!=mobile_matrices[-1], 'Camera did not move')
    for x,y in zip(mobile_matrices[4:20],mobile_matrices[5:21]):require(y[0][3]<x[0][3], 'Camera path reversed or frozen')
    for view in c.supervision['views'].values():
        require(view['surface_measurement_status']=='not_measured' and view['surface_queries_ref'] is None, 'Foreign obstruction labels')
    counts={'images':125,'new_images':22,'reused_images':103,'streams':5,'world_samples':25,
            'new_joint_projections':1408,'total_joint_projections':8000,'unique_3d_joints':1600,
            'subsets':775,'order_permutations':permutations,'temporal_scenarios':3,'temporal_ticks':75,
            'presentation_fps':25,'presentation_duration_seconds':1.0,'first_surface_status':'not_measured'}
    return counts, {'schema':'dancemotion.step58.reader_trace.v1','history_limit_samples_per_stream':8,'scenarios':traces}
