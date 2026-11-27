"""Explicit capture-time illumination, separate from the immutable motion source.

This module does not render, build bodies, rebake animation, save native scenes,
or simulate. The existing capture loop calls this boundary and the shared room
light adapter. Historical captures without a lighting request retain their source
illumination and original annotation contract.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
import re

SCHEMA = 'dancemotion.capture_lighting.v1'
CAPTURE_SCHEMA = 'dancemotion.fixed_camera_geometric_capture.v3'
KEYS = {'schema', 'id', 'inspection_report', 'inspection_report_sha256',
        'source_manifest', 'source_sha256', 'lighting'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_request(value, bundle):
    from stage_lighting import validate_lighting
    require(type(value) is dict and set(value) == KEYS, 'Unexpected capture lighting request fields')
    require(value['schema'] == SCHEMA, 'Unsupported capture lighting request')
    require(isinstance(value['id'], str) and re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', value['id']),
            'Unsafe lighting identity')
    require(value['inspection_report'] == bundle['report_relative'] and
            value['inspection_report_sha256'] == bundle['input_sha256'][bundle['report_relative']],
            'Lighting request belongs to a different native readback')
    require(value['source_manifest'] == bundle['source_relative'] and
            value['source_sha256'] == bundle['report']['source_sha256'],
            'Lighting request belongs to a different motion source')
    validate_lighting(value['lighting'])
    return copy.deepcopy(value)


def effective_lighting(bundle):
    request = bundle.get('capture_lighting')
    return copy.deepcopy(bundle['clip']['stage']['lighting'] if request is None else request['lighting'])


def _numeric(value):
    if type(value) in (int, float):
        require(math.isfinite(value), 'Nonfinite material property')
        return value
    if type(value) in (str, bool) or value is None:
        return value
    try:
        return [_numeric(v) for v in value]
    except TypeError as error:
        raise ValueError('Unsupported material socket type in fixed-material capture') from error


def material_snapshot(scene):
    """Read all assigned material node inputs/links without editing the materials."""
    mats = {m.name: m for o in scene.objects if o.type == 'MESH'
            for m in o.data.materials if m is not None}
    result = {}
    for name, mat in sorted(mats.items()):
        require(mat.use_nodes and mat.node_tree is not None, 'Node material required')
        require(not mat.animation_data and not mat.node_tree.animation_data,
                'Animated materials are outside this lighting-only comparison')
        nodes = []
        for n in sorted(mat.node_tree.nodes, key=lambda x: x.name):
            # The established room/mannequin materials have no texture, script,
            # group, or custom shader path. Refuse an unmeasured new appearance.
            require(n.type in ('BSDF_PRINCIPLED', 'OUTPUT_MATERIAL'),
                    'Unsupported shader node in fixed-material lighting comparison: '+n.type)
            nodes.append({'name': n.name, 'type': n.type, 'mute': n.mute,
                          'inputs': {str(i)+':'+s.name: _numeric(s.default_value)
                                     for i,s in enumerate(n.inputs) if hasattr(s, 'default_value')}})
        links = sorted([l.from_node.name, l.from_socket.name, l.to_node.name, l.to_socket.name]
                       for l in mat.node_tree.links)
        result[name] = {'diffuse_color': list(mat.diffuse_color), 'nodes': nodes, 'links': links}
    require(result, 'Missing assigned materials')
    raw = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    return {'sha256': hashlib.sha256(raw).hexdigest(), 'materials': len(result)}


def prepare_native(bpy, bundle, size):
    """Compare the same evaluated samples across one declared light replacement."""
    from stage_scene import apply_lighting, verify_lighting
    from lighting_study import nonlighting_snapshot
    scene = bpy.context.scene
    source = verify_lighting(bpy, scene, bundle['clip']['stage']['lighting'])
    before = []
    for frame in bundle['selected']:
        scene.frame_set(frame['frame'], subframe=0.0); bpy.context.view_layer.update()
        before.append({'source_frame':frame['frame'], 'geometry':nonlighting_snapshot(bpy,scene,size),
                       'materials':material_snapshot(scene)})
    applied = apply_lighting(bpy, scene, effective_lighting(bundle))
    pairs = []
    for row in before:
        scene.frame_set(row['source_frame'],subframe=0.0); bpy.context.view_layer.update()
        after = {'source_frame':row['source_frame'], 'geometry':nonlighting_snapshot(bpy,scene,size),
                 'materials':material_snapshot(scene)}
        require(row == after, 'Lighting replacement changed nonlighting geometry/cameras/materials')
        require(verify_lighting(bpy,scene,effective_lighting(bundle)) == applied,
                'Applied lighting changed across sampled frames')
        pairs.append({'source_frame':row['source_frame'], 'before':row, 'after':after})
    return {'source_lighting_observation':source, 'effective_lighting_observation':applied,
            'sample_invariance':pairs, 'native_scene_saved':False}


def verify_observation(row, spec):
    """Check serialized native light settings; no claim of photometric realism."""
    require(isinstance(row,dict) and row.get('light_count') == len(spec['positions_m']),
            'Native light count mismatch')
    def close(a,b):
        return type(a) in (int,float) and math.isfinite(a) and abs(a-b) <= 2e-6
    require(close(row.get('world_strength'),spec['world_strength']), 'Native world strength mismatch')
    lights=row.get('lights',[])
    require(len(lights)==len(spec['positions_m']), 'Missing native lights')
    for i,(light,pos) in enumerate(zip(lights,spec['positions_m']),1):
        require(light.get('name')==f'Room.Light{i:02d}', 'Native light identity mismatch')
        xyz=light.get('location_m')
        require(isinstance(xyz,list) and len(xyz)==3 and all(close(a,b) for a,b in zip(xyz,pos)),
                'Native light location mismatch')
        require(close(light.get('power_w'),spec['area_power_w']) and close(light.get('size_m'),spec['area_size_m']),
                'Native light power/size mismatch')
        require(light.get('normalize') is True and light.get('shadows') is True
                and type(light.get('shadow_jitter')) is bool, 'Native light semantics mismatch')


def verify_native(manifest, bundle):
    request = bundle.get('capture_lighting')
    require(manifest.get('lighting_request_file') == bundle.get('lighting_request_file'),
            'Capture lighting request file mismatch')
    require(manifest.get('capture_lighting') == request, 'Capture lighting declaration mismatch')
    if request is None:
        require('capture_lighting' not in manifest['native_checks'], 'Undeclared native lighting replacement')
        return
    checks=manifest['native_checks'].get('capture_lighting',{})
    verify_observation(checks.get('source_lighting_observation'),bundle['clip']['stage']['lighting'])
    effective=checks.get('effective_lighting_observation')
    verify_observation(effective,request['lighting'])
    require(checks.get('native_scene_saved') is False, 'Capture must not save the native scene')
    rows=checks.get('sample_invariance',[])
    frames=[f['frame'] for f in bundle['selected']]
    require([r.get('source_frame') for r in rows]==frames, 'Missing lighting invariance sample')
    lookup={}
    for row in rows:
        b,a=row.get('before'),row.get('after')
        require(isinstance(b,dict) and b==a and b.get('source_frame')==row['source_frame'],
                'Nonlighting sample changed under lighting replacement')
        for k in ('geometry','materials'):
            h=b.get(k,{}).get('sha256')
            require(isinstance(h,str) and re.fullmatch('[0-9a-f]{64}',h), 'Invalid invariance digest')
        require(b['geometry'].get('frame')==row['source_frame'] and b['geometry'].get('subframe')==0.,
                'Invariance sample uses another frame')
        require(type(b['materials'].get('materials')) is int and b['materials']['materials']>0,
                'Material coverage missing')
        lookup[row['source_frame']]=b
    for image in manifest['images']:
        w=image.get('native_witness',{});row=lookup[image['source_frame']]
        require(w.get('scene_snapshot_before')==row['geometry']['sha256'], 'Rendered geometry differs from lighting audit')
        require(w.get('materials_before')==w.get('materials_after')==row['materials'],
                'Material appearance changed during render')
        require(w.get('lighting_before')==w.get('lighting_after')==effective,
                'Rendered light settings differ from declared effective lighting')
