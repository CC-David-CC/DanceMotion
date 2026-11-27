"""Compose new camera observations with existing truth; the reader stays unchanged."""
from __future__ import annotations
import copy,itertools,json,os
from pathlib import Path
from dm57_common import *

def build(root,modules):
    io=modules['dm55_io'];Catalog=modules['dm55_catalog'].Catalog
    work='data/observations_step56/'
    prior=Catalog(strict(safe(root,work+'observations.json').read_bytes()),strict(safe(root,work+'supervision.json').read_bytes()),
                  strict(safe(root,work+'artifacts.json').read_bytes())['items'])
    rel=f'data/{CAPTURE}/annotations.json';m=strict(safe(root,rel).read_bytes())
    require(m['schema']==modules['capture_cameras'].CAPTURE_SCHEMA and m['camera_order']==[CAMERA],'Wrong camera capture')
    require(m['selected_source_frames']==list(FRAMES),'Wrong smoke sample coverage')
    observations=copy.deepcopy(prior.observations);truth=copy.deepcopy(prior.supervision);assets=copy.deepcopy(prior.assets)
    wanted={wid for wid,w in truth['world_samples'].items() if w['source_frame'] in FRAMES}
    truth['world_samples']={k:v for k,v in truth['world_samples'].items() if k in wanted}
    truth['views']={k:v for k,v in truth['views'].items() if v['world_sample_id'] in wanted}
    truth['bindings']={k:v for k,v in truth['bindings'].items() if v['view_id'] in truth['views']}
    observations['items']=[r for r in observations['items'] if r['id'] in truth['bindings']]
    byframe={w['source_frame']:wid for wid,w in truth['world_samples'].items()}
    session=next(iter(truth['sessions']));require(len(truth['sessions'])==1,'Mixed appearance sessions')
    def ref(path,pointer=''):
        aid=io.object_id('asset',[path,sha(safe(root,path))]);assets[aid]={'path':path,'sha256':sha(safe(root,path)),
                            'kind':'rgb_image' if path.endswith('.png') else 'supervision_source'}
        return {'asset_id':aid,'pointer':pointer}
    moving_stream=io.object_id('stream',[session,CAMERA]);store=io.Store(root,assets)
    for i,im in enumerate(m['images']):
        frame=im['source_frame'];wid=byframe[frame];w=truth['world_samples'][wid]
        require(im['time_seconds']==w['timestamp_s'],'Moving camera retimed world')
        original=store.resolve(w['joint_truth_ref'])
        modules['capture_core'].verify_frame_truth(m['frames'][i],{
            'source_frame':frame,'source_sample_index':frame-1,'time_seconds':w['timestamp_s'],
            'nominal_time_seconds':(frame-1)/100,'people':original})
        vid=io.object_id('view',[wid,CAMERA]);oid=io.object_id('obs',[moving_stream,im['time_seconds'],im['file']['sha256']])
        truth['views'][vid]={'world_sample_id':wid,'source_camera_id':CAMERA,
            'camera_sample_ref':ref(rel,f'/camera_samples/{frame}/{CAMERA}'),
            'projected_labels_ref':ref(rel,f'/images/{i}/people'),'surface_queries_ref':None,'surface_query_indices':[],
            'surface_measurement_status':'not_measured'}
        truth['bindings'][oid]={'view_id':vid,'appearance_session_id':session}
        observations['items'].append({'id':oid,'stream_id':moving_stream,'timestamp_s':im['time_seconds'],
            'width':im['file']['width'],'height':im['file']['height'],'image_asset_id':ref(im['path'])['asset_id']})
    truth['source_acceptance']['additional_camera_report']=ref(f'data/{CAPTURE}/report.json')
    observations['items'].sort(key=lambda r:r['id'])
    return Catalog(observations,truth,assets)

def check_catalog(catalog,root,modules):
    io=modules['dm55_io'];store=io.Store(root,catalog.assets);TemporalReader=modules['dm56_temporal'].TemporalReader
    require(len(catalog.by_id)==15 and len(catalog.stream_ids)==5,'Expected 15 real images in five persistent streams')
    require(len(catalog.supervision['world_samples'])==3,'World truth duplicated by adding camera')
    groups=catalog.all_groups(budget=100);require(len(groups)==93,'Missing five-camera subsets')
    permutations=0
    for g in groups:
        target=catalog.group_target(g)
        for ids in itertools.permutations(g['observation_ids']):
            require(catalog.group(ids)==g and catalog.group_target(catalog.group(ids))==target,'Camera order changed target')
            permutations+=1
    bytime={t:[oid for oid,r in catalog.by_id.items() if r['timestamp_s']==t] for t in sorted({r['timestamp_s'] for r in catalog.by_id.values()})}
    reader=TemporalReader(catalog,store);clocks=[]
    for t,ids in bytime.items():
        packet=reader.advance(t,ids);require(len(packet.new_observations)==5,'Missing current camera input')
        for row in packet.new_observations:
            require(set(row.__dataclass_fields__)=={'observation_token','stream_token','timestamp_s','width','height','png_bytes'},'Truth leaked into image input')
        clocks.append(t)
    for sid in catalog.stream_ids:require(len(catalog.history(sid))==3,'Broken persistent stream')
    moving=[catalog.supervised(oid)['view'] for oid in catalog.by_id if catalog.supervised(oid)['view']['source_camera_id']==CAMERA]
    samples=[store.resolve(v['camera_sample_ref']) for v in moving]
    require(len({json.dumps(x['native_signature']['matrix_world']) for x in samples})==3,'New camera never moved')
    return {'observations':15,'streams':5,'world_samples':3,'synchronous_subsets':93,'order_permutations':permutations,
            'unchanged_fixed_images_reused':12,'new_images':3,'new_joint_projections':192,'combined_joint_projections':960,
            'first_surface_status':'not_measured','moving_camera_estimated':False,'learned_fusion_performed':False,
            'reader':'unchanged Step55 Catalog.inputs + Step56 TemporalReader','exact_times':clocks}
