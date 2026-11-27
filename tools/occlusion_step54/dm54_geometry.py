"""Serializable evaluated mesh evidence and calibrated camera-to-joint queries.

No geometry builder, renderer, physics, or anatomical visibility inference.
The established MeshRayIndex and watertight triangle predicate are reused.
"""
from __future__ import annotations
import hashlib
import json
import math
import struct
from collections import Counter, defaultdict
from dm54_common import require

MESH_SCHEMA = 'dancemotion.evaluated_scene_triangles.v1'
SEMANTICS = {
    'purpose':'first_surface_before_joint_center; NOT anatomical_visibility_or_pixel_observability',
    'geometry':'evaluated_render_meshes; no_collision_proxy_substitution',
    'ray':'perspective_camera_center_through_original_world_joint',
    'interval':'camera_near_clip_plane_included; joint_center_excluded',
    'distance':'meters_along_normalized_world_ray_from_near_clip_start',
    'surfaces':'two_sided_opaque_triangles; materials_must_be_opaque_and_unculled',
    'ties':'exactly_equal_distance_selects_lowest_global_triangle_index',
    'ordering':'objects_sorted_by_name; native_loop_triangle_order_within_object',
    'numerics':'existing_double_precision_watertight_predicate; not_exact_arithmetic',
    'same_dancer':'first_object_belongs_to_target_dancer; not_a_visible_joint_claim',
    'no_intersection':'no_hit_on_declared_half_open_segment; not_a_visibility_claim',
    'lighting':'one_shared_geometric_observation_for_three_hash_bound_appearances',
    'world_transform':'float64_evaluation_of_copied_native_matrix_and_local_vertices',
}


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def vector(value, n=3):
    require(isinstance(value, (list, tuple)) and len(value) == n and all(finite(x) for x in value),
            'Invalid finite vector')
    return list(value)


def registry_for(ids, capsules, room):
    require(1 <= len(ids) <= 10 and len(ids) == len(set(ids)), 'Invalid dancer registry')
    from stage_scene import room_objects
    result = {}
    for name, (_, _, kind) in room_objects(room).items():
        result[name] = {'owner_id':None, 'kind':'environment', 'primitive':kind, 'part':'mesh'}
    for pid in sorted(ids):
        for c in capsules:
            for part in (('start',) if c.start == c.end else ('start', 'end', 'body')):
                result[f'{pid}.{c.name}.{part}'] = {
                    'owner_id':pid, 'kind':'dancer', 'primitive':c.name, 'part':part}
        for side in ('left', 'right'):
            result[f'{pid}.{side}.shoe'] = {
                'owner_id':pid, 'kind':'dancer', 'primitive':f'shoe.{side}', 'part':'mesh'}
    return dict(sorted(result.items()))


def snapshot_from_evidence(evidence):
    """Rebuild the exact existing lighting_study.nonlighting_snapshot digest."""
    require(evidence['schema'] == MESH_SCHEMA, 'Wrong mesh evidence schema')
    h = hashlib.sha256(); count = 0; vertices = 0; cameras = {}; names = []
    for row in evidence['objects']:
        meta = row['metadata']; names.append(meta['name']); count += 1
        h.update(json.dumps(meta, sort_keys=True, allow_nan=False).encode())
        if meta['type'] == 'MESH':
            points = row['vertices_local']
            require(meta['vertex_count'] == len(points), 'Mesh vertex count mismatch')
            for v in points: h.update(struct.pack('>ddd', *vector(v)))
            vertices += len(points)
        elif meta['type'] == 'CAMERA':
            cameras[meta['name']] = meta['camera']
    require(names == sorted(set(names)), 'Evidence objects must be sorted and unique')
    return {'sha256':h.hexdigest(), 'objects':count, 'evaluated_mesh_vertices':vertices,
            'cameras':cameras, 'frame':evidence['source_frame'], 'subframe':evidence['subframe']}


def validate_tessellation(polygons, triangles, vertex_count):
    """Every polygon has a complete consistently oriented triangulated boundary.

This is a coverage/integrity audit of native tessellation, not a new tessellator.
The native triangle diagonals remain evidence from Blender.
"""
    require(isinstance(polygons, list) and polygons, 'Missing mesh polygons')
    by_polygon = defaultdict(list)
    for p in polygons:
        require(isinstance(p, list) and len(p) >= 3 and len(p) == len(set(p))
                and all(type(i) is int and 0 <= i < vertex_count for i in p), 'Invalid polygon')
    for t in triangles:
        require(set(t) == {'vertices', 'polygon_index'}, 'Invalid triangle fields')
        pi = t['polygon_index']; v = t['vertices']
        require(type(pi) is int and 0 <= pi < len(polygons), 'Triangle assigned to wrong polygon')
        require(isinstance(v, list) and len(v) == 3 and len(set(v)) == 3
                and all(type(i) is int and i in polygons[pi] for i in v), 'Invalid triangle vertices')
        by_polygon[pi].append(v)
    require(set(by_polygon) == set(range(len(polygons))), 'Missing polygon triangulation')
    for pi, polygon in enumerate(polygons):
        ts = by_polygon[pi]
        require(len(ts) == len(polygon)-2, 'Incomplete polygon triangle coverage')
        require(len({tuple(sorted(t)) for t in ts}) == len(ts), 'Duplicate triangle')
        edges = Counter((t[i], t[(i+1)%3]) for t in ts for i in range(3))
        require(all(n == 1 for n in edges.values()), 'Duplicate oriented mesh edge')
        boundary = Counter((polygon[i], polygon[(i+1)%len(polygon)]) for i in range(len(polygon)))
        remaining = Counter({e:n for e,n in edges.items() if edges[(e[1], e[0])] == 0})
        require(remaining == boundary, 'Triangulation does not preserve polygon boundary')
        # All triangles belong to one connected disk, not disconnected closed pieces.
        connected = {0}
        while True:
            found = {j for j,t in enumerate(ts) if j not in connected and any(
                     len(set(t)&set(ts[k])) == 2 for k in connected)}
            if not found: break
            connected |= found
        require(len(connected) == len(ts), 'Disconnected triangulation')


def world_geometry(evidence, expected_registry):
    require(evidence.get('schema') == MESH_SCHEMA and evidence.get('subframe') == 0., 'Invalid evaluated evidence')
    require(evidence.get('registry') == expected_registry, 'Mesh ownership/coverage registry changed')
    names = [r['metadata']['name'] for r in evidence['objects']]
    require(names == sorted(set(names)), 'Duplicate or unordered evidence objects')
    actual_mesh = {r['metadata']['name'] for r in evidence['objects'] if r['metadata']['type'] == 'MESH'}
    require(actual_mesh == set(expected_registry), 'Missing or unregistered mesh')
    vertices = []; triangles = []; owners = []; object_names = []; object_triangles = {}
    for row in evidence['objects']:
        meta = row['metadata']; name = meta['name']
        matrix = meta['matrix_world']
        require(len(matrix) == 4 and all(len(vector(r,4)) == 4 for r in matrix)
                and matrix[3] == [0.,0.,0.,1.], 'Invalid object matrix')
        require(type(meta.get('hide_render')) is bool and meta['hide_render'] is False, 'Hidden evidence object')
        if meta['type'] != 'MESH':
            require(meta['type'] == 'CAMERA' and set(row) == {'metadata'}, 'Unsupported nonmesh object')
            continue
        require(set(row) == {'metadata','vertices_local','loop_triangles'}, 'Unexpected mesh evidence fields')
        local = [vector(v) for v in row['vertices_local']]
        require(len(local) == meta['vertex_count'] and len(local) > 0, 'Invalid mesh vertex inventory')
        validate_tessellation(meta['polygons'], row['loop_triangles'], len(local))
        offset = len(vertices); start = len(triangles)
        vertices.extend([math.fsum(matrix[i][j]*v[j] for j in range(3))+matrix[i][3]
                         for i in range(3)] for v in local)
        for t in row['loop_triangles']:
            triangles.append([offset+i for i in t['vertices']])
            object_names.append(name); owners.append(expected_registry[name]['owner_id'])
        object_triangles[name] = [start, len(triangles)]
    require(triangles and all(all(finite(x) for x in v) for v in vertices), 'Nonfinite/empty world geometry')
    return {'vertices':vertices, 'triangles':triangles, 'object_names':object_names,
            'owners':owners, 'registry':expected_registry, 'object_triangles':object_triangles}


def perspective_segment(point, camera):
    """Use the existing calibrated camera; clip distances are camera-Z, not ray length."""
    import capture_core as core
    point = vector(point)
    require(camera == core.calibration(camera['native_signature']), 'Camera calibration differs from shared projector')
    e = camera['world_to_camera_cv_4x4']
    depth = math.fsum(e[2][j]*point[j] for j in range(3)) + e[2][3]
    if depth <= 1e-12:
        return {'domain_status':'behind_or_on_focal_plane', 'projection':None, 'segment':None}
    projection = core.project(point, camera)
    near, far = camera['native_signature']['clip']
    if depth < near: reason = 'before_near_clip'
    elif depth > far: reason = 'beyond_far_clip'
    elif not projection['in_image']: reason = 'outside_image'
    elif depth == near: reason = 'empty_near_clip_segment'
    else: reason = None
    if reason is not None:
        return {'domain_status':reason, 'projection':projection, 'segment':None}
    center = [r[3] for r in camera['native_signature']['matrix_world'][:3]]
    delta = [p-c for p,c in zip(point,center)]; distance = math.hypot(*delta)
    require(distance > 0 and math.isfinite(distance), 'Invalid perspective ray length')
    direction = [x/distance for x in delta]
    # The native camera basis may have float32 roundoff; use its actual inverse.
    forward_per_m = math.fsum(e[2][j]*direction[j] for j in range(3))
    camera_zero = math.fsum(e[2][j]*center[j] for j in range(3)) + e[2][3]
    require(forward_per_m > 0, 'Perspective ray points backwards')
    start_distance = (near-camera_zero)/forward_per_m
    origin = [c+start_distance*d for c,d in zip(center,direction)]
    maximum = distance-start_distance
    require(maximum > 0 and all(finite(x) for x in origin), 'Empty/nonfinite perspective segment')
    return {'domain_status':'query', 'projection':projection,
            'segment':{'origin_world':origin, 'direction_world':direction, 'max_distance_m':maximum,
                       'camera_center_world':center, 'near_start_distance_m':start_distance,
                       'camera_to_joint_distance_m':distance}}


def surface_observation(point, camera, target_owner, geometry, index):
    q = perspective_segment(point, camera)
    hit = None; classification = 'outside_camera_domain'
    if q['domain_status'] == 'query':
        seg = q['segment']; classification = 'no_intersection'
        value = index.ray_cast(seg['origin_world'], seg['direction_world'], seg['max_distance_m'])
        if value is not None:
            position, tid, distance = value
            obj = geometry['object_names'][tid]; info = geometry['registry'][obj]
            owner = info['owner_id']
            classification = 'environment' if owner is None else ('same_dancer' if owner == target_owner else 'other_dancer')
            hit = {'triangle_index':tid, 'object_name':obj, **info,
                   'triangle_world':[geometry['vertices'][i] for i in geometry['triangles'][tid]],
                   'position_world':list(position), 'distance_m':distance,
                   'camera_distance_m':seg['near_start_distance_m']+distance,
                   'distance_before_joint_m':seg['max_distance_m']-distance}
    return {**q, 'classification':classification, 'hit':hit}


def close_records(a, b, tolerance=1e-10):
    """Roundoff-only recheck; identities, indices, triangles and schema stay exact."""
    if type(a) in (float,int) and type(b) in (float,int):
        require(finite(a) and finite(b) and abs(a-b) <= tolerance, 'Numeric ray evidence mismatch')
    elif isinstance(a, dict) and isinstance(b, dict):
        require(set(a) == set(b), 'Ray record fields changed')
        for k in a:
            if k in ('triangle_index','triangle_world','object_name','owner_id','classification','domain_status'):
                require(a[k] == b[k], 'Ray attribution/triangle changed: '+k)
            else: close_records(a[k],b[k],tolerance)
    elif isinstance(a, list) and isinstance(b, list):
        require(len(a) == len(b), 'Ray record size changed')
        for x,y in zip(a,b): close_records(x,y,tolerance)
    else:
        require(type(a) == type(b) and a == b, 'Ray evidence mismatch')


def query_rows(frame, image, camera, geometry, index):
    """Only add a parallel observation. Original projection records stay intact."""
    output = []
    people = {p['id']:p for p in frame['people']}
    for person in image['people']:
        truth = people[person['id']]
        for joint, projection in person['joints'].items():
            point = truth['joints_world_m'][joint]
            observation = surface_observation(point,camera,person['id'],geometry,index)
            close_records(observation.pop('projection'),projection)
            output.append({'source_frame':frame['source_frame'], 'time_seconds':frame['time_seconds'],
                'source_sample_index':frame['source_sample_index'], 'camera_id':image['camera_id'],
                'person_id':person['id'], 'joint':joint, 'recording_sample':truth.get('recording_sample'),
                'joint_world_m':point, 'original_projection':projection, 'surface':observation})
    return output


def counts(rows):
    c = Counter(r['surface']['classification'] for r in rows)
    return {k:c[k] for k in ('same_dancer','other_dancer','environment','no_intersection','outside_camera_domain')}
