"""Human-only synchronized diagnostic; all numeric evidence remains source-derived."""
from __future__ import annotations
import json
import os
from dm61_common import *


def render_page(root, cat, data, modules, timeline):
    store = modules['dm55_io'].Store(root, cat.assets)
    material = data['material_plan']; sample_ids = list(material['samples'])
    samples = [{'id': sid, **material['samples'][sid]} for sid in sample_ids]
    states = list(modules['dm59_measure'].STATES)
    frames = []
    for f in FRAMES:
        views = []
        for oid, row in cat.by_id.items():
            s = cat.supervised(oid)
            if s['world_sample']['source_frame'] != f: continue
            v = s['view']; record = store.resolve(v['surface_exposure_ref'])
            rays = []
            for q in record['joint_queries']:
                surface = q['surface']; hit = surface['hit']
                rays.append({'person_id':q['person_id'],'joint':q['joint'],'classification':surface['classification'],
                    'pixel_xy':q['original_projection']['pixel_xy'],'joint_world_m':q['joint_world_m'],
                    'first_object':None if hit is None else hit['object_name'],
                    'first_owner':None if hit is None else hit['owner_id'],
                    'distance_before_joint_m':None if hit is None else hit['distance_before_joint_m']})
            probes = []
            for sid in sample_ids:
                r = record['surface_samples'][sid]; p = r['projection']; hit = r['hit']
                probes.append([states.index(r['state']), None if p is None else p['pixel_xy'],
                               None if hit is None else hit['object_name'],
                               None if hit is None else hit['distance_before_target_m'],
                               r.get('endpoint_competitor'), None if hit is None else hit['owner_id']])
            image = cat.assets[row['image_asset_id']]['path']
            views.append({'observation_id':oid,'stream_id':row['stream_id'],'camera_id':v['source_camera_id'],
                          'width':row['width'],'height':row['height'],
                          'image':os.path.relpath(image, VIEW).replace(os.sep, '/'),
                          'people':store.resolve(v['projected_labels_ref']), 'joint_evidence':rays,
                          'surface_samples':probes, 'complete_pose_target_ref':v['complete_pose_target_ref']})
        views.sort(key=lambda v: (v['camera_id'] != CAMERA, v['camera_id']))
        frames.append({'frame':f,'time_seconds':data['frames'][f]['truth']['time_seconds'],
                       'world_sample_id':data['frames'][f]['world_id'],'views':views})
    payload = {'role':'SUPERVISOR_DIAGNOSTIC_NOT_MODEL_INPUT','fps':25,'new_camera':CAMERA,
               'frames':frames,'samples':samples,'states':states,'edges':data['edges'],
               'camera_order':[v['camera_id'] for v in frames[0]['views']],
               'witnesses':[{**w,'sample_index':sample_ids.index(w['sample_id'])} for w in data['design']['witnesses']],
               'timeline':timeline}
    raw = json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    template = safe(HERE, 'review.html').read_text()
    require(template.count('@@DATA@@') == 1, 'Diagnostic template marker changed')
    return template.replace('@@DATA@@', raw).encode()
