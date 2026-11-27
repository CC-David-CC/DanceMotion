"""A reference-shaped MECHANICAL MANNEQUIN, not human biomechanics.

All 32 canonical frames survive. Only declared physical joints move. Fixed
frames reject nonidentity rotations; hinge inputs reject off-axis rotations.
Mass/inertia come from additive solid primitive/convex-hull geometry at a common
density, uniformly scaled to a declared 70 kg design load. Overlapping shapes
are additive masses, NOT a disjoint tissue model or a volume-union calculation.
Ground contacts only. No actuator, controller, balance, self-contact or training.
"""
from __future__ import annotations
import math
import xml.etree.ElementTree as ET
from pose_bridge import (require, quaternion, vector, validate_person, format_vector)
from kinematics import IDENTITY, rotate
from surface_geometry import body_capsules
from shoe_geometry import shoe_mesh, STATIONS

PROFILE_ID = 'dancemotion.mechanical_mannequin_ground_probe.v1'
DESIGN_MASS_KG = 70.0
GEOMETRY_TOLERANCE_M = 1e-6
G = 9.81


def joint_profile(rig):
    """Named engineering ranges, not anatomical measurements or a human model."""
    p = {n: {'type': 'fixed'} for n in rig.order}
    p[rig.root] = {'type': 'free'}
    for n, limit in [('lumbar', 30), ('thoracic', 30), ('neck', 45)]:
        p[n] = {'type': 'ball', 'range_rad': [0., math.radians(limit)]}
    for side, sign in [('left', -1), ('right', 1)]:
        for part, limit in [('shoulder', 150), ('wrist', 60), ('hip', 120)]:
            p[f'{side}_{part}'] = {'type': 'ball', 'range_rad': [0., math.radians(limit)]}
        definitions = [('elbow', (1, 0, sign), (0, 150)),
                       ('knee', (-1, 0, 0), (0, 150)),
                       ('ankle', (1, 0, 0), (-70, 40)),
                       ('mtp', (1, 0, 0), (-20, 80))]
        for part, axis, limits in definitions:
            norm = math.hypot(*axis)
            p[f'{side}_{part}'] = {'type': 'hinge',
                'axis': [x/norm for x in axis],
                'range_rad': [math.radians(x) for x in limits]}
    require(set(p) == set(rig.order), 'Profile and canonical rig names differ')
    return p


def angle_about_axis(q, axis, name):
    """No projection of incompatible input: a wrong rotation axis is an error."""
    q = quaternion(q, name)
    if q[0] < 0:
        q = tuple(-x for x in q)
    along = sum(x*y for x, y in zip(q[1:], axis))
    orthogonal = math.hypot(*(q[i+1] - along*axis[i] for i in range(3)))
    require(orthogonal <= 1e-10, f'{name}: quaternion is not on the physical hinge axis')
    return 2*math.atan2(along, q[0])


def checked_coordinates(rig, person, profile):
    pos, rotations = validate_person(rig, person)
    coordinates = {}
    for name in rig.order:
        q, spec = rotations[name], profile[name]
        kind = spec['type']
        if kind == 'free':
            coordinates[name] = (*pos, *q)
        elif kind == 'fixed':
            error = min(math.dist(q, IDENTITY), math.dist(q, (-1, 0, 0, 0)))
            require(error <= 1e-10, f'{name}: this physical profile fixes the frame')
            coordinates[name] = ()
        elif kind == 'hinge':
            angle = angle_about_axis(q, spec['axis'], name)
            lo, hi = spec['range_rad']
            require(lo-1e-10 <= angle <= hi+1e-10, f'{name}: outside engineering hinge range')
            coordinates[name] = (angle,)
        else:
            require(kind == 'ball', f'{name}: unknown physical joint kind')
            angle = 2*math.atan2(math.hypot(*q[1:]), abs(q[0]))
            require(angle <= spec['range_rad'][1] + 1e-10,
                    f'{name}: outside engineering ball range')
            coordinates[name] = q
    return coordinates


def canonical_from_qpos(rig, qpos, mapping, profile, person_id):
    """Decode actual physics state. Do not clamp numerical limit violations."""
    rotations = {}
    root = None
    for name in rig.order:
        spec, entry = profile[name], mapping[name]
        a, kind = entry['qpos_address'], spec['type']
        if kind == 'fixed':
            q = IDENTITY
        elif kind == 'free':
            root = list(vector(tuple(float(x) for x in qpos[a:a+3]), 3, 'root'))
            q = quaternion(tuple(float(x) for x in qpos[a+3:a+7]), name)
        elif kind == 'ball':
            q = quaternion(tuple(float(x) for x in qpos[a:a+4]), name)
        else:
            angle = float(qpos[a])
            require(math.isfinite(angle), f'{name}: nonfinite hinge')
            q = (math.cos(angle/2), *(math.sin(angle/2)*x for x in spec['axis']))
        rotations[name] = list(q)
    return {'id': person_id, 'root_position': root, 'local_rotations': rotations}


def encode_qpos(rig, person, mapping, profile, nq):
    coordinates = checked_coordinates(rig, person, profile)
    out = [0.0]*nq
    slots = set()
    for name in rig.order:
        values = coordinates[name]
        if not values:
            continue
        a = mapping[name]['qpos_address']
        require(type(a) is int and a >= 0, 'Invalid native qpos address')
        indexes = set(range(a, a+len(values)))
        require(not (slots & indexes), 'Overlapping native qpos addresses')
        slots |= indexes
        out[a:a+len(values)] = values
    require(slots == set(range(nq)) and len(out) == nq, 'Incomplete native qpos coverage')
    return out


def proxy_geometries(rig):
    """Exact existing body capsules + explicit two-part articulated foot approximation.

Each adjacent rest-shoe ring pair forms one convex section. Sections 0..3
are attached to the ankle, and sections 4..5 to the MTP frame. This retains the
arch instead of filling it with a whole-foot hull. The MTP seam still differs
from the renderer's flexible connecting skin.
No claim of identical complete shoe surfaces is made.
"""
    require(len(STATIONS) == 7, 'Reference shoe station count changed')
    pos, ori = rig.forward()
    geoms = []
    for c in body_capsules(rig):
        owner = c.start
        require(c.start == c.end or rig.joints[c.end].parent == owner,
                'Capsule endpoints must share a rigid parent segment')
        a = [0., 0., 0.]
        b = [y-x for x, y in zip(pos[c.start], pos[c.end])]
        geoms.append({'name': 'surface_'+c.name, 'owner': owner,
            'type': 'sphere' if c.start == c.end else 'capsule',
            'start': a, 'end': b, 'radius': c.radius,
            'reference_capsule': c.name})
    for side in ('left', 'right'):
        vertices, _ = shoe_mesh(pos, ori, side)
        require(len(vertices) == 86, 'Reference shoe sampling changed')
        for section in range(6):
            owner = side+('_ankle' if section < 4 else '_mtp')
            indices = range(12*section, 12*(section+2))
            geoms.append({'name': f'sole_{side}_section_{section:02d}', 'type': 'mesh',
                'owner': owner, 'side': side, 'section': section,
                'reference_vertex_indices': list(indices),
                'vertices': [[v[k]-pos[owner][k] for k in range(3)]
                             for i in indices for v in [vertices[i]]],
                'mesh_inertia': 'convex'})
    return geoms


def proxy_world_points(geom, positions, orientations):
    if geom['type'] == 'mesh':
        points = geom['vertices']
    else:
        points = [geom['start'], geom['end']]
    owner = geom['owner']
    return [tuple(positions[owner][i] + rotated[i] for i in range(3))
            for p in points for rotated in [rotate(orientations[owner], p)]]


def proxy_minimum_z(geoms, positions, orientations):
    values = []
    for geom in geoms:
        v = min(p[2] for p in proxy_world_points(geom, positions, orientations))
        if geom['type'] != 'mesh':
            v -= geom['radius']
        values.append(v)
    return min(values)


def source_proxy_audit(rig, person, geoms):
    positions, orientations = rig.forward(person['local_rotations'], person['root_position'])
    error, displacement = 0., 0.
    for side in ('left', 'right'):
        ref, _ = shoe_mesh(positions, orientations, side)
        parts = [g for g in geoms if g.get('side') == side]
        points = [p for g in parts for p in proxy_world_points(g, positions, orientations)]
        error = max(error, abs(min(p[2] for p in points) - min(p[2] for p in ref)))
        for g in parts:
            for p, index in zip(proxy_world_points(g, positions, orientations),
                                g['reference_vertex_indices']):
                displacement = max(displacement, math.dist(p, ref[index]))
    return error, displacement


def make_xml(rig, profile, geoms, timestep=.001):
    require(type(timestep) in (int, float) and math.isfinite(timestep) and 0 < timestep <= .002,
            'Invalid physics timestep')
    root = ET.Element('mujoco', model='DanceMotion_mechanical_ground_probe_v1')
    ET.SubElement(root, 'compiler', angle='radian', inertiafromgeom='true',
                  settotalmass=str(DESIGN_MASS_KG), fusestatic='false', alignfree='false')
    option = ET.SubElement(root, 'option', timestep=format(timestep, '.17g'), gravity='0 0 -9.81',
                          integrator='implicitfast', solver='Newton', cone='elliptic',
                          iterations='100', tolerance='1e-10')
    ET.SubElement(option, 'flag', autoreset='disable', energy='enable')
    custom = ET.SubElement(root, 'custom')
    ET.SubElement(custom, 'text', name='profile', data=PROFILE_ID)
    ET.SubElement(custom, 'text', name='scope',
        data='ENGINEERING MANNEQUIN. Geometry-derived additive masses, ground contacts only. NOT human biomechanics. No controller.')
    default = ET.SubElement(root, 'default')
    ET.SubElement(default, 'geom', density='1000', contype='2', conaffinity='1', condim='3',
                  friction='0.8 0.005 0.0001', solref='0.01 1', solimp='0.9 0.95 0.001',
                  margin='0', gap='0', rgba='0.25 0.55 0.75 1')
    asset = ET.SubElement(root, 'asset')
    for g in geoms:
        if g['type'] == 'mesh':
            ET.SubElement(asset, 'mesh', name=g['name']+'_mesh', inertia='convex',
                          vertex=format_vector([x for p in g['vertices'] for x in p]))
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='8 6 0.1',
                  contype='1', conaffinity='2', density='0', rgba='0.55 0.52 0.48 1')
    # A light is only for the optional physics replay viewer, not a recording camera.
    ET.SubElement(world, 'light', pos='2 -3 5', dir='-0.3 0.5 -1', diffuse='0.8 0.8 0.8')
    bodies = {}
    for name in rig.order:
        joint, spec = rig.joints[name], profile[name]
        parent = world if joint.parent is None else bodies[joint.parent]
        offset = (0., 0., .97) if joint.parent is None else joint.offset
        body = ET.SubElement(parent, 'body', name='body_'+name, pos=format_vector(offset))
        kind = spec['type']
        if kind == 'free':
            ET.SubElement(body, 'freejoint', name='joint_'+name, align='false')
        elif kind != 'fixed':
            attrs = {'name': 'joint_'+name, 'type': kind, 'pos': '0 0 0', 'limited': 'true',
                     'range': format_vector(spec['range_rad']), 'damping': '0.5',
                     'stiffness': '0', 'armature': '0', 'frictionloss': '0'}
            if kind == 'hinge':
                attrs['axis'] = format_vector(spec['axis'])
            ET.SubElement(body, 'joint', **attrs)
        for g in (g for g in geoms if g['owner'] == name):
            attrs = {'name': g['name'], 'type': g['type']}
            if g['type'] == 'mesh':
                attrs.update(mesh=g['name']+'_mesh', rgba='0.1 0.6 0.55 1')
            else:
                attrs['size'] = format(g['radius'], '.17g')
                if g['type'] == 'sphere':
                    attrs['pos'] = format_vector(g['start'])
                    if g['reference_capsule'] == 'head_volume':
                        attrs['rgba'] = '0.7 0.25 0.25 1'
                else:
                    attrs['fromto'] = format_vector(g['start']+g['end'])
            ET.SubElement(body, 'geom', **attrs)
        bodies[name] = body
    ET.indent(root, space='  ')
    return ET.tostring(root, encoding='unicode')+'\n'


def profile_record(rig, profile, geoms):
    kinds = {kind: sum(p['type'] == kind for p in profile.values())
             for kind in ('free', 'ball', 'hinge', 'fixed')}
    return {'schema': PROFILE_ID, 'canonical_frames': len(rig.order), 'joint_kinds': kinds,
        'joints': profile, 'geometries': geoms,
        'design_mass_kg': DESIGN_MASS_KG,
        'mass_model': 'Additive uniform-density capsules, spheres and convex foot hulls, uniformly rescaled to 70 kg. Overlaps count additively. Not anatomical masses.',
        'joint_limits': 'Engineering envelope of this fixture, not human range-of-motion data.',
        'foot_model': 'Two articulated rigid parts per foot, assembled from six adjacent-ring convex sections. The arch is segmented; the flexible MTP connecting skin is not reproduced exactly.',
        'contact_scope': 'Floor versus actor only. No self-contact or simultaneous people.',
        'passive_joint_damping_Nm_s_per_rad': .5,
        'controller': None,
        'geometry_claim': 'Exact reference body capsules; approximate foot collision hulls. No rendered surface is changed to match them.'}
