"""One fixed box-room profile and shared geometry checks for 1--10 people.

This module has no Blender or learning dependency. Frames remain authoritative.
The named room/camera profile is intentionally bounded, not a general camera API.
A new profile requires new validation rather than silently refitting the cameras.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import tempfile

from stage_lighting import PRESETS, lighting_spec, validate_lighting
from kinematics import make_dancer
from make_releve_sequence import build_clip as build_releve, material_anchor_indices
from scene_contract import require_name, validate_scene
from surface_geometry import body_capsules, evaluate_surface

ROOT = Path(__file__).resolve().parents[1]
PROFILE = 'dancemotion.box_stage.v1'
SLOTS = ((0.,-1.2),(0.,1.2),(-2.,-1.2),(-2.,1.2),(2.,-1.2),(2.,1.2),
         (-4.,-1.2),(-4.,1.2),(4.,-1.2),(4.,1.2))
TOL = 1e-8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def stage_spec(lighting='neutral'):
    """Fresh values; no actor count or actor bounds enter this specification."""
    cameras = []
    for name, x, y in (('room_NE',7.4,5.4),('room_NW',-7.4,5.4),
                       ('room_SW',-7.4,-5.4),('room_SE',7.4,-5.4)):
        cameras.append({'id':name, 'location_m':[x,y,3.4], 'target_m':[0.,0.,1.0]})
    return {
        'schema':PROFILE,
        'room':{'interior_m':[16.,12.,4.], 'wall_thickness_m':0.12,
                'floor_top_z_m':0., 'ceiling':True},
        'capture_rig':{'profile':'fixed_ideal_pinhole_corners.v1',
            'resolution':[1280,720], 'lens_mm':20., 'sensor_width_mm':36.,
            'sensor_height_mm':20.25, 'sensor_fit':'HORIZONTAL',
            'shift':[0.,0.], 'pixel_aspect':[1.,1.], 'clip_m':[0.05,100.],
            'cameras':cameras},
        'inspection_start':{'location_m':[7.1,5.1,3.25], 'target_m':[0.,0.,1.0],
                            'lens_mm':20.},
        'lighting':lighting_spec(lighting),
    }


def validate_stage(spec):
    # The room, recording rig and inspector start remain the fixed fixture.
    # Lighting is an independent, explicitly validated input, not a camera mode.
    require(isinstance(spec, dict), 'stage must be an object')
    fixed = {k:v for k,v in spec.items() if k != 'lighting'}
    expected = {k:v for k,v in stage_spec().items() if k != 'lighting'}
    require(digest(fixed) == digest(expected),
            'Unsupported or modified box-stage profile; do not silently refit cameras')
    validate_lighting(spec.get('lighting'))
    return spec


def motion_spec(count, choreography):
    require(type(count) is int and 1 <= count <= 10, 'Dancer count must be an integer from 1 through 10')
    require(choreography in ('unison','staggered'), 'Choreography must be unison or staggered')
    return {'model':'existing_anchored_releve_room_layout.v1',
            'choreography':choreography,
            'provenance':'Existing procedural Step 27 motion; no human recordings or pose weights',
            'instances':[{'id':f'dancer_{i+1:03d}', 'slot_xy_m':list(SLOTS[i]),
                          'template_index':0 if choreography == 'unison' else i%3}
                         for i in range(count)]}


def build_clip(count=10, choreography='staggered', lighting='neutral'):
    motion = motion_spec(count, choreography)
    base = build_releve()
    first = base['frames'][0]['people']
    frames = []
    for frame in base['frames']:
        people = []
        for inst in motion['instances']:
            index = inst['template_index']
            person = copy.deepcopy(frame['people'][index])
            person['id'] = inst['id']
            person['root_position'][0] += inst['slot_xy_m'][0] - first[index]['root_position'][0]
            person['root_position'][1] += inst['slot_xy_m'][1]
            people.append(person)
        frames.append({'frame':frame['frame'], 'people':people})
    return {'schema':'dancemotion.scene.v1','fps':base['fps'], 'stage':stage_spec(lighting),
            'motion':motion, 'frames':frames}


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def unit(a):
    d = math.hypot(*a)
    require(d > 1e-12, 'Degenerate camera basis')
    return tuple(x/d for x in a)


def camera_matrix(camera):
    o = camera['location_m']
    forward = unit(tuple(t-x for t,x in zip(camera['target_m'],o)))
    right = unit(cross(forward,(0.,0.,1.)))
    up = cross(right,forward)
    return [[right[d],up[d],-forward[d],o[d]] for d in range(3)] + [[0.,0.,0.,1.]]


def project(point, camera, rig):
    """Ideal pinhole, horizontal sensor fit, square pixels, top-left coordinates.

    Only the declared zero-shift profile is supported. No lens distortion,
    antialiasing, visibility, or camera calibration estimation is implied.
    """
    matrix = camera_matrix(camera)
    delta = [point[d]-matrix[d][3] for d in range(3)]
    x,y,z = [sum(matrix[d][axis]*delta[d] for d in range(3)) for axis in range(3)]
    depth = -z
    require(depth > 0, 'Point behind camera')
    w,h = rig['resolution']
    f = w*rig['lens_mm']/rig['sensor_width_mm']
    return (w/2 + f*x/depth, h/2 - f*y/depth, depth)


def surface_box(positions, surface, capsules):
    points = []
    for c in capsules:
        for joint in {c.start,c.end}:
            p = positions[joint]
            points.extend(tuple(p[d]+sign*c.radius for d in range(3)) for sign in (-1,1))
    for shoe in surface['shoes'].values():
        points.extend(shoe['vertices'])
    return ([min(p[d] for p in points) for d in range(3)],
            [max(p[d] for p in points) for d in range(3)])


def box_corners(bounds):
    return itertools.product(*zip(*bounds))


def compare_prescribed_samples(clip, expected):
    """Recipe equality is distinct from general geometry; old assertions remain."""
    require(clip['motion'] == expected['motion'], 'Motion instance metadata changed')
    require(clip['fps'] == expected['fps'] and len(clip['frames']) == len(expected['frames']),
            'Sample clock or frame coverage differs from the motion prescription')
    for frame, ref in zip(clip['frames'],expected['frames']):
        require(frame['frame'] == ref['frame'], 'Changed source sample number')
        actual = {p['id']:p for p in frame['people']}
        reference = {p['id']:p for p in ref['people']}
        require(set(actual) == set(reference), 'Actor identity/count changed across samples')
        for pid,p in actual.items():
            target=reference[pid]
            require(math.dist(p['root_position'],target['root_position']) < TOL, 'Changed prescribed root')
            require(set(p['local_rotations']) == set(target['local_rotations']), 'Changed motion joints')
            for name,q in p['local_rotations'].items():
                expected_q=target['local_rotations'][name]
                require(min(math.dist(q,expected_q),math.dist(q,[-x for x in expected_q])) < TOL,
                        'Changed prescribed joint rotation')
            require(p.get('intent_label') == target.get('intent_label'), 'Changed intent label')


def measure_geometry(clip):
    """Shared stage geometry: measure floor/anchor motion, require room framing.

    Geometric observations are not motion intent. Authored planted-foot recipes
    enforce their exact contacts in analyze_clip; recordings enforce exact
    fidelity to their hash-bound samples. Neither origin changes these measures.
    """
    validate_scene(clip);validate_stage(clip.get('stage'))
    ids={p['id'] for p in clip['frames'][0]['people']};count=len(ids)
    require(1 <= count <= 10, 'Room population must be from 1 through 10')
    require([f['frame'] for f in clip['frames']] == list(range(1,len(clip['frames'])+1)),
            'Room samples must be complete and consecutive from frame 1')
    rig = make_dancer(); capsules = body_capsules(rig)
    camera_spec = clip['stage']['capture_rig']
    anchors = {}
    minimum_floor = math.inf; drift = 0.; pair_gap = math.inf; wall_gap = math.inf
    margins = {c['id']:math.inf for c in camera_spec['cameras']}
    depth_range = [math.inf,-math.inf]
    comparisons = states = 0
    for frame in clip['frames']:
        require({p['id'] for p in frame['people']} == ids, 'Room population changed')
        actual={p['id']:p for p in frame['people']};boxes=[]
        for pid,p in actual.items():
            positions, rotations = rig.forward(p['local_rotations'],p['root_position'])
            surface = evaluate_surface(positions,rotations,capsules)
            minimum_floor = min(minimum_floor,surface['minimum_clearance'])
            for side in ('left','right'):
                for name, index in material_anchor_indices().items():
                    key=(pid,side,name); point=surface['shoes'][side]['vertices'][index]
                    if key not in anchors: anchors[key]=point
                    drift=max(drift,math.dist(point,anchors[key]))
            bounds = surface_box(positions,surface,capsules); boxes.append(bounds)
            lo,hi=bounds
            wall_gap=min(wall_gap,lo[0]+8,8-hi[0],lo[1]+6,6-hi[1],4-hi[2])
            for cam in camera_spec['cameras']:
                for point in box_corners(bounds):
                    u,v,depth=project(point,cam,camera_spec); w,h=camera_spec['resolution']
                    margin=min(u/w,1-u/w,v/h,1-v/h)
                    margins[cam['id']]=min(margins[cam['id']],margin)
                    require(camera_spec['clip_m'][0] < depth < camera_spec['clip_m'][1], 'Camera clipping')
                    depth_range=[min(depth_range[0],depth),max(depth_range[1],depth)]
                    comparisons += 1
            states += 1
        for a,b in itertools.combinations(boxes,2):
            gap=max(max(a[0][d]-b[1][d],b[0][d]-a[1][d]) for d in range(3))
            pair_gap=min(pair_gap,gap)
            require(gap >= 0.2,'Conservative actor boxes overlap or have inadequate separation')
    require(wall_gap > 0.2,'Actor geometry is too close to a wall or ceiling')
    require(min(margins.values()) > 0.05,'Fixed room cameras do not frame the dancers with 5% margin')
    return {'status':'BOX_STAGE_GEOMETRY_CHECKED','person_count':count,'source_samples':len(clip['frames']),
            'person_states_checked':states,'choreography':clip.get('motion',{}).get('choreography',clip.get('motion',{}).get('arrangement')),
            'stage_sha256':digest(clip['stage']), 'capture_rig_sha256':digest(camera_spec),
            'lighting_sha256':digest(clip['stage']['lighting']),
            'minimum_active_surface_clearance_m':minimum_floor,
            'maximum_material_anchor_drift_m':drift,
            'minimum_actor_box_gap_m':None if count==1 else pair_gap,
            'minimum_wall_ceiling_gap_m':wall_gap,
            'minimum_normalized_camera_margin':margins, 'camera_depth_range_m':depth_range,
            'projected_box_corner_checks':comparisons,
            'limitations':['Sampled scene geometry; motion prescription is checked separately',
                'Camera containment is not visibility; dancers may obstruct one another',
                'No dynamics, balance, self-collision or learned-observer assessment',
                'Native room, cameras, playback and GUI remain separate checks']}



def analyze_geometry(clip):
    """Validate authored planted-foot geometry even without recipe comparison.

    Keep authoring requirements distinct from measurement of recorded outcomes.
    Both origins use measure_geometry; no permissive bypass flag is accepted.
    """
    report = measure_geometry(clip)
    require(report['minimum_active_surface_clearance_m'] >= -TOL, 'Surface penetrates the floor')
    require(report['maximum_material_anchor_drift_m'] < TOL, 'Planted material anchors moved')
    report['status'] = 'BOX_STAGE_SOURCE_VERIFIED'
    return report


def analyze_clip(clip):
    """Declared recipe matching followed by one common scene-geometry audit."""
    validate_scene(clip);validate_stage(clip.get('stage'))
    count=len(clip['frames'][0]['people']);motion=clip.get('motion')
    require(isinstance(motion,dict),'Missing motion prescription')
    model=motion.get('model')
    if model == 'existing_anchored_releve_room_layout.v1':
        expected=build_clip(count,motion.get('choreography'))
    elif model == 'procedural_upper_phrase.v1':
        from upper_phrase import FPS, compile_frames
        expected={'fps':FPS,'motion':motion,'frames':compile_frames(motion)}
    elif model in ('recorded_canonical.v1', 'recorded_instances.v1'):
        from recorded_motion import validate_recorded_clip
        recording = validate_recorded_clip(clip, ROOT)
        report = measure_geometry(clip)
        report.update(status='BOX_STAGE_SOURCE_VERIFIED', motion_model=model,
                      recorded_sample_match=True, recording=recording)
        report['limitations'][0] = ('Recorded physical states are reproduced, not idealized; floor penetration '
                                    'and material motion remain measurements, not repaired poses')
        report['limitations'][2] = 'No new dynamics or contact validity inferred from faithful playback'
        return report
    else:
        raise ValueError('Unsupported stage motion model')
    compare_prescribed_samples(clip,expected)
    report=analyze_geometry(clip)
    report['motion_model']=model;report['prescribed_sample_match']=True
    if model == 'existing_anchored_releve_room_layout.v1':
        report['limitations'][0]='Only the inherited anchored releve motion, no locomotion or new choreography'
    else:
        from upper_phrase import analyze_phrase
        report['phrase_analysis']=analyze_phrase(clip)
        report['limitations'][0]='Authored upper-body phrase over repeated anchored releve; no locomotion or physical validity'
        report['limitations'][2]='No dynamics, balance, whole-body self-collision certification or learned-observer assessment'
    return report


def output_path(relative):
    p=ROOT/relative
    for x in (p,*p.parents):
        if x==ROOT: break
        require(not x.is_symlink(),f'Refusing symlink output: {x}')
    p.resolve().relative_to(ROOT)
    return p


def publish_json(path,value):
    """Create-only publication: a different run is never overwritten."""
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--people',type=int,default=10)
    parser.add_argument('--choreography',choices=('unison','staggered'),default='staggered')
    parser.add_argument('--output-name',default='box_stage_10')
    parser.add_argument('--lighting', choices=PRESETS, default='neutral')
    args=parser.parse_args(); name=require_name(args.output_name,'Output name')
    clip_path=output_path(Path('data')/(name+'.json'))
    report_path=output_path(Path('data')/(name+'_math_report.json'))
    require(not clip_path.exists() and not report_path.exists(),'Output exists; use another --output-name')
    clip=build_clip(args.people,args.choreography,args.lighting);report=analyze_clip(clip)
    publish_json(clip_path,clip)
    report['source_sha256']=hashlib.sha256(clip_path.read_bytes()).hexdigest()
    publish_json(report_path,report)
    print('BOX_STAGE_SOURCE_VERIFIED',flush=True)
    print(f'People: {args.people} | Samples: 96 | Choreography: {args.choreography}')
    print('Lighting:',args.lighting, '| Lighting SHA256:',digest(clip['stage']['lighting']))
    print('Fixed capture-rig SHA256:',report['capture_rig_sha256'])
    print('Minimum framing margins:',report['minimum_normalized_camera_margin'])
    print('Source:',clip_path);print('Math report:',report_path)
    print('No rendering, native playback or model training performed.')

if __name__=='__main__': main()
