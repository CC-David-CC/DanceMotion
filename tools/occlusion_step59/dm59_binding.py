"""Resolve accepted observations to exact world targets and sampled cameras."""
from __future__ import annotations
from collections import defaultdict
from dm59_common import *


def inputs(root, modules, verify_hashes=True):
    if verify_hashes: checkpoint(root)
    m=modules; core=m['capture_core']
    report=read(root,SOURCE+'/report.json')
    require(report['status']=='MOVING_CAMERA_SEQUENCE_VERIFIED' and report['counts']['images']==125,'Step58 is not complete')
    registry=read(root,SOURCE+'/artifacts.json')['items']
    catalog=m['dm55_catalog'].Catalog(read(root,SOURCE+'/observations.json'),read(root,SOURCE+'/supervision.json'),registry)
    store=m['dm55_io'].Store(root,catalog.assets)
    require(len(catalog.by_id)==125 and len(catalog.stream_ids)==5,'Expected the accepted five-view fixture')
    fixed=read(root,'data/capture_step52_sequence/annotations.json')
    smoke=read(root,'data/capture_step57_smoke/annotations.json')
    missing=read(root,'data/capture_step58_missing/annotations.json')
    require(fixed['render_settings']==smoke['render_settings']==missing['render_settings'],'Render profile differs')
    require(fixed['selected_source_frames']==list(FRAMES),'Unexpected source clock')
    native={r['source_frame']:r for r in missing['native_checks']['camera_addition']['samples']}
    require(set(native)==set(FRAMES),'Native path witness incomplete')
    by_image={im['path']:im for cap in (fixed,smoke,missing) for im in cap['images']}
    frames={}; views={}; byframe=defaultdict(list)
    for wid,w in catalog.supervision['world_samples'].items():
        f=w['source_frame']; require(f not in frames,'Duplicate world sample')
        truth=next(x for x in fixed['frames'] if x['source_frame']==f)
        require(truth['people']==store.resolve(w['joint_truth_ref']) and truth['time_seconds']==w['timestamp_s'],'World-target mismatch')
        source=store.resolve(w['source_state_ref'])
        require(source['frame']==f and source['time_seconds']==w['timestamp_s'],'Source clock mismatch')
        require([p['canonical_state'] for p in truth['people']]==source['people'],'Canonical state mismatch')
        require(len(truth['people'])==2 and all(len(p['joints_world_m'])==32 for p in truth['people']),'Wrong body inventory')
        frames[f]={'world_id':wid,'world':w,'truth':truth,'source':source,'native':native[f]}
    require(sorted(frames)==list(FRAMES),'Missing source times')
    for oid,row in catalog.by_id.items():
        sup=catalog.supervised(oid);v=sup['view'];wid=v['world_sample_id'];f=sup['world_sample']['source_frame']
        require(v['surface_measurement_status']=='not_measured','Original obstruction status changed')
        asset=catalog.assets[row['image_asset_id']];im=by_image[asset['path']]
        require(im['file']['sha256']==asset['sha256'],'Image binding mismatch')
        require(im['source_frame']==f and im['time_seconds']==row['timestamp_s'] and im['camera_id']==v['source_camera_id'],'Image observation mismatch')
        cal=store.resolve(v['camera_sample_ref']); labels=store.resolve(v['projected_labels_ref'])
        require(cal==core.calibration(cal['native_signature']),'Camera not calibrated by shared projector')
        require(labels==im['people'],'Detached projected labels')
        core.verify_image_people(labels,core.expected_image_people(frames[f]['truth'],cal))
        witness=im['native_witness']; ref=frames[f]['native']
        if v['source_camera_id']=='camera_mobile_001':
            require(cal==ref['sampled_cameras']['camera_mobile_001'],'Wrong moving-camera timestamp')
            require(witness['original_snapshot_before']==witness['original_snapshot_after']==ref['original_snapshot'],'Scene changed at moving capture')
        else:
            require(witness['scene_snapshot_before']==witness['scene_snapshot_after']==ref['original_snapshot']['sha256'],'Fixed image uses different world')
        vid=sup['binding']['view_id']
        require(vid not in views,'Duplicate view')
        views[vid]={'id':vid,'observation_id':oid,'stream_id':row['stream_id'],'world_id':wid,'source_frame':f,
                    'time_seconds':row['timestamp_s'],'camera_id':v['source_camera_id'],'camera':cal,'image':im}
        byframe[f].append(vid)
    for f,ids in byframe.items():
        require(len(ids)==5 and len({views[v]['camera_id'] for v in ids})==5,'Incomplete timestamp views')
        byframe[f]=sorted(ids,key=lambda v:views[v]['camera_id'])
    return {'catalog':catalog,'store':store,'frames':frames,'views':views,'byframe':dict(byframe),
            'render_settings':fixed['render_settings'],'edges':fixed['skeleton_edges'],
            'ids':[p['id'] for p in fixed['frames'][0]['people']]}
