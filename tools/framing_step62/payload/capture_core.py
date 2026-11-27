"""Shared contracts for explicit original-sample, fixed-camera capture schedules.

No Blender/MuJoCo imports, dependency installation, or scene mutation here.
Pixels use the top-left IMAGE EDGE as origin; pixel (i,j) has center
(i+0.5,j+0.5). Camera CV axes are right/down/forward. In-frame is not visibility.
"""
from __future__ import annotations
import copy
import hashlib
import html
import json
import math
from pathlib import Path
import re
import struct
import sys
import zlib

SCHEMA = 'dancemotion.fixed_camera_geometric_capture.v2'
from capture_schedule import build_schedule, validate_selection, validate_request, verify_schedule
DEFAULT_FRAMES = (301, 551, 1101)
CAMERAS = ('room_NE', 'room_NW', 'room_SW', 'room_SE')
GEOMETRY_TOLERANCE_M = 1e-6
PROJECTION_TOLERANCE_PX = 0.002
KINEMATIC_TOLERANCE_M = 1e-10
DERIVED_PIXEL_TOLERANCE_PX = 1e-8
SEMANTICS = {
    'label_kind': 'simulator_geometric_ground_truth',
    'pixel_coordinates': 'continuous_top_left_image_edge_xy; pixel(i,j)_center=(i+0.5,j+0.5)',
    'world_coordinates': 'right_handed; X_right_Y_forward_Z_up; meters',
    'camera_coordinates': 'CV: X_right_Y_down_Z_forward; depth_is_camera_Z_in_meters',
    'projection': 'ideal_pinhole; no_lens_distortion',
    'visibility': 'not_evaluated; in_image_and_within_clip_are_geometric_flags_only',
    'identity': 'simulator_supplied; no_detection_tracking_or_association',
    'joint_positions': 'canonical_joint_centers; not_observed_surface_landmarks',
    'time': 'exact_saved_source_timestamp; nominal_sample_time_is_separate',
    'coverage': 'explicit_selected_samples; not_a_complete_source_sequence_or_training_split',
}
LIMITATIONS = [
    'Explicit selected timestamps and four fixed cameras of one recorded mechanical mannequin.',
    'Projection and calibration checks do not identify landmarks from pixels.',
    'Visibility, occlusion, segmentation and correspondence inference are not evaluated.',
    'No simulation, retargeting, floor correction, interpolation or model training.',
    'Anatomical and physical-model limitations of the recording are inherited.',
    'Raw images are not overlaid, cropped, resized or relit; HTML overlays are separate.',
    'File hashes bind artifacts, not cryptographic proof of an untrusted renderer.',
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    def constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    def walk(x):
        if type(x) is float:
            require(math.isfinite(x), 'Nonfinite JSON number')
        elif isinstance(x, dict):
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    walk(result)
    return result


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode()


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def safe_path(root, relative, *, must_exist=True):
    root = Path(root).resolve()
    require(isinstance(relative, str) and relative and '\\' not in relative,
            'Expected a project-relative path')
    p = Path(relative)
    require(not p.is_absolute() and '..' not in p.parts and p.parts, 'Path escapes project')
    current = root
    for part in p.parts:
        current /= part
        require(not current.is_symlink(), f'Symlink path refused: {current}')
    current.resolve().relative_to(root)
    if must_exist: require(current.is_file(), f'Missing ordinary file: {current}')
    return current


def output_name(value):
    require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', value)
            and value not in ('.', '..'), 'Unsafe output name')
    return value


def publish(path, value):
    """Create-only. No existing success, input or partial artifact is overwritten."""
    p = Path(path)
    require(not p.is_symlink(), 'Refusing symlink publication')
    raw = value if isinstance(value, bytes) else json_bytes(value)
    with p.open('xb') as f: f.write(raw)


def parse_frames(value):
    require(isinstance(value, str), 'Frames must be comma-separated integers')
    tokens = value.split(',')
    require(all(re.fullmatch(r'[1-9][0-9]*', t.strip()) for t in tokens), 'Invalid frame selection')
    frames = tuple(int(t) for t in tokens)
    require(len(frames) == 3 and tuple(sorted(set(frames))) == frames,
            'This smoke test requires exactly three unique increasing frames')
    return frames


def check_dependencies(root):
    manifest = strict_json((Path(__file__).parent/'dependencies.json').read_bytes())
    for rel, digest in manifest.items():
        require(sha_file(safe_path(root, rel)) == digest,
                f'Installed source differs from the Step 39 capture interface: {rel}; do not overwrite it')
    return manifest


def bind_inputs(root, report_relative, frames=None, *, schedule_file=None, lighting_request_file=None, camera_request_file=None):
    root = Path(root).resolve()
    request = None
    schedule_inputs = {}
    if schedule_file is not None:
        require(frames is None, 'Choose either smoke frames or an explicit schedule, not both')
        schedule_path = safe_path(root, schedule_file)
        request = validate_request(strict_json(schedule_path.read_bytes()))
        frames = tuple(request['source_frames'])
        schedule_inputs[schedule_file] = sha_file(schedule_path)
    frames = validate_selection(frames)
    schedule_request = request
    deps = check_dependencies(root)
    sys.path.insert(0, str(root/'src')) if str(root/'src') not in sys.path else None
    from recorded_motion import validate_recorded_clip, RECORDED_MODELS
    from inspection_scene import plan_scene
    from box_stage import validate_stage
    report_path = safe_path(root, report_relative)
    report_raw = report_path.read_bytes()
    report = strict_json(report_raw)
    require(report.get('schema') == 'dancemotion.inspection_scene.v1'
            and report.get('status') == 'INSPECTION_SCENE_VERIFIED'
            and report.get('verified_after_native_file_reopen') is True,
            'Expected the completed Step 39 native readback report')
    source_relative = report.get('source_manifest')
    source_path = safe_path(root, source_relative)
    source_raw = source_path.read_bytes()
    require(sha_bytes(source_raw) == report.get('source_sha256'), 'Source differs from verified animation')
    clip = strict_json(source_raw)
    require(clip.get('motion', {}).get('model') in RECORDED_MODELS, 'Actual recorded motion required')
    recording = validate_recorded_clip(clip, root)
    stage = validate_stage(clip['stage'])
    plan = plan_scene(clip)
    require(tuple(plan['camera_names']) == CAMERAS, 'Expected exactly the four fixed room cameras')
    require(1 <= len(plan['ids']) <= 10 and len(clip['frames']) == report.get('source_samples')
            and clip['fps'] == report.get('fps') == 100, 'Unexpected source clock/count/people')
    require(report.get('person_count') == len(plan['ids'])
            and report.get('person_states_checked') == len(plan['ids'])*len(clip['frames']),
            'Native readback did not cover every person sample')
    require(report.get('fixed_camera_count') == 4 and set(report.get('fixed_cameras', {})) == set(CAMERAS),
            'Incorrect recording camera set in receipt')
    require(report.get('box_stage', {}).get('native_checks', {}).get('status') == 'BOX_STAGE_NATIVE_VERIFIED',
            'Missing room readback acceptance')
    require(report.get('sample_geometry_tolerance_m') == GEOMETRY_TOLERANCE_M, 'Unexpected geometry audit tolerance')
    if request is not None:
        require(request['source_manifest'] == source_relative and request['source_sha256'] == sha_bytes(source_raw)
                and request['source_fps'] == clip['fps'], 'Schedule is bound to another recording')
    available = {f['frame']: f for f in clip['frames']}
    require(set(frames) <= set(available), 'Requested frame is not an original recorded sample')
    selected = [available[f] for f in frames]
    for f in selected:
        require(finite_number(f['time_seconds'])
                and abs(f['time_seconds'] - (f['frame']-1)/clip['fps']) <= 1e-8, 'Source clock mismatch')
    blend_relative = report.get('blend_file')
    require(isinstance(blend_relative, str) and blend_relative.startswith('scenes/')
            and blend_relative.endswith('.blend'), 'Expected existing inspection .blend')
    blend_path = safe_path(root, blend_relative)
    require(sha_file(blend_path) == report.get('blend_sha256'),
            'Existing .blend differs from its verified file; preserve it and use the original export')
    inputs = dict(recording['input_sha256'])
    inputs.update(deps)
    inputs.update(schedule_inputs)
    inputs.update({report_relative:sha_bytes(report_raw), source_relative:sha_bytes(source_raw),
                   blend_relative:report['blend_sha256']})
    bundle = dict(root=root, report=report, report_relative=report_relative, clip=clip,
                selected=selected, plan=plan, recording=recording,
                source_relative=source_relative, blend_relative=blend_relative,
                input_sha256=inputs, schedule_file=schedule_file,
                capture_schedule=build_schedule(selected, clip['fps'],
                    None if request is None else request['presentation_fps'],
                    camera_order=None if request is None else request['camera_order']))
    bundle['lighting_request_file'] = lighting_request_file
    bundle['capture_lighting'] = None
    if lighting_request_file is not None:
        from capture_lighting import validate_request as validate_lighting_request
        path = safe_path(root, lighting_request_file)
        raw = path.read_bytes()
        bundle['capture_lighting'] = validate_lighting_request(strict_json(raw), bundle)
        bundle['input_sha256'][lighting_request_file] = sha_bytes(raw)
    bundle['camera_request_file'] = camera_request_file
    bundle['camera_request'] = None
    if camera_request_file is not None:
        from capture_cameras import validate_request as validate_cameras
        require(lighting_request_file is None, 'Camera-only qualification cannot also change lighting')
        path = safe_path(root, camera_request_file)
        bundle['camera_request'] = validate_cameras(strict_json(path.read_bytes()), bundle)
        bundle['input_sha256'][camera_request_file] = sha_file(path)
        request = bundle['camera_request']
        require(schedule_request is None or schedule_request['camera_order'] == request['camera_order'],
                'Work request camera inventory differs from declared camera request')
        baseline = safe_path(root, request['baseline_annotations'])
        require(sha_file(baseline) == request['baseline_annotations_sha256'], 'Accepted fixed-image annotations changed')
        old = strict_json(baseline.read_bytes())
        require(old['source_manifest'] == source_relative and old['inspection_report'] == report_relative
                and old['input_sha256'][source_relative] == report['source_sha256'], 'Wrong fixed-image scene reference')
        require(set(frames) <= set(old['selected_source_frames']), 'No accepted fixed images for these samples')
        bundle['input_sha256'][request['baseline_annotations']] = sha_file(baseline)
        bundle['capture_schedule'] = build_schedule(selected, clip['fps'],
            None if schedule_request is None else schedule_request['presentation_fps'],
            camera_order=request['camera_order'])
    else:
        require(bundle['capture_schedule']['camera_order'] == list(CAMERAS),
                'An undeclared camera cannot be selected by a work request')
    return bundle


def recheck_inputs(root, inputs):
    for relative, digest in inputs.items():
        require(sha_file(safe_path(root, relative)) == digest, f'Input changed: {relative}')


def inverse_affine(matrix):
    require(isinstance(matrix, list) and len(matrix) == 4
            and all(isinstance(r, list) and len(r) == 4 for r in matrix), 'Expected 4x4 camera matrix')
    require(all(finite_number(v) for r in matrix for v in r), 'Nonfinite camera matrix')
    require(matrix[3] == [0, 0, 0, 1], 'Camera matrix is not affine')
    a = [row[:3] + [float(i == j) for j in range(3)] for i, row in enumerate(matrix[:3])]
    for col in range(3):
        pivot = max(range(col, 3), key=lambda i:abs(a[i][col]))
        require(abs(a[pivot][col]) > 1e-12, 'Singular camera basis')
        a[col], a[pivot] = a[pivot], a[col]
        v = a[col][col]; a[col] = [x/v for x in a[col]]
        for i in range(3):
            if i != col:
                v = a[i][col]; a[i] = [x-v*y for x,y in zip(a[i],a[col])]
    inv = [row[3:] for row in a]
    return [row + [-sum(row[k]*matrix[k][3] for k in range(3))] for row in inv] + [[0.,0.,0.,1.]]


def calibration(signature):
    s = copy.deepcopy(signature)
    require(s.get('type') == 'PERSP' and s.get('sensor_fit') == 'HORIZONTAL'
            and s.get('shift') == [0., 0.], 'Only the declared unshifted pinhole camera is supported')
    w,h = s['resolution']
    require(type(w) is int and type(h) is int and w > 0 and h > 0, 'Invalid camera resolution')
    for key in ('lens','sensor_width','sensor_height'):
        require(finite_number(s.get(key)) and s[key] > 0, 'Invalid camera parameter: '+key)
    m = s['matrix_world']
    inv = inverse_affine(m)
    for i in range(3):
        for j in range(3):
            require(abs(sum(m[k][i]*m[k][j] for k in range(3))-float(i==j)) < 2e-6,
                    'Scaled or nonorthogonal camera basis')
    det=(m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
         -m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
         +m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
    require(det > 0, 'Reflected camera basis')
    require(len(s['clip']) == 2 and all(finite_number(v) for v in s['clip'])
            and 0 < s['clip'][0] < s['clip'][1], 'Invalid clipping range')
    cv = [[v*(1 if i in (0,3) else -1) for v in row] for i,row in enumerate(inv)]
    focal = w*s['lens']/s['sensor_width']
    return {'native_signature':s, 'K':[[focal,0.,w/2],[0.,focal,h/2],[0.,0.,1.]],
            'world_to_camera_cv_4x4':cv, 'pixel_aspect':[1.,1.],
            'distortion_model':'none', 'depth_of_field':False}


def project(point, camera):
    require(isinstance(point,(list,tuple)) and len(point)==3 and all(finite_number(x) for x in point),
            'Invalid world joint')
    e = camera['world_to_camera_cv_4x4']; k = camera['K']
    xyz = [sum(e[i][j]*point[j] for j in range(3))+e[i][3] for i in range(3)]
    depth = xyz[2]
    require(math.isfinite(depth) and depth > 1e-12, 'Sample behind camera or on focal plane')
    xy = [k[0][0]*xyz[0]/depth+k[0][2], k[1][1]*xyz[1]/depth+k[1][2]]
    w,h = camera['native_signature']['resolution']; near,far = camera['native_signature']['clip']
    return {'pixel_xy':xy, 'camera_depth_m':depth,
            'in_image':0 <= xy[0] < w and 0 <= xy[1] < h,
            'within_clip':near <= depth <= far}


def frame_truth(frame, fps, provenance=None):
    from kinematics import make_dancer
    from inspection_scene import evaluate_pose
    from surface_geometry import body_capsules
    rig = make_dancer(); capsules = body_capsules(rig)
    people = []
    for person in frame['people']:
        positions, surface = evaluate_pose(rig,capsules,person)
        people.append({'id':person['id'], 'canonical_state':copy.deepcopy(person),
                       'joints_world_m':{n:list(positions[n]) for n in rig.order},
                       'minimum_render_surface_clearance_m':surface['minimum_clearance']})
    if provenance is not None:
        registry = {v['id']:v for v in provenance['instances']}
        for person in people:
            inst = registry[person['id']]
            person['recording_sample'] = {'recording_id':inst['recording_id'],
                'source_person_id':inst['source_person_id'], 'source_sample_index':frame['frame']-1,
                'source_time_seconds':frame['time_seconds']}
    return {'source_frame':frame['frame'], 'source_sample_index':frame['frame']-1,
            'time_seconds':frame['time_seconds'], 'nominal_time_seconds':(frame['frame']-1)/fps,
            'people':people}


def dataset_header(bundle, name):
    from kinematics import make_dancer
    from recorded_motion import annotation_provenance
    provenance = annotation_provenance(bundle['clip'])
    rig = make_dancer()
    result = {'schema':SCHEMA, 'status':'CAPTURE_RENDER_COMPLETE', 'output_name':output_name(name),
            'semantics':copy.deepcopy(SEMANTICS), 'source_manifest':bundle['source_relative'],
            'inspection_report':bundle['report_relative'], 'blend_file':bundle['blend_relative'],
            'source_sample_count':len(bundle['clip']['frames']), 'source_fps':bundle['clip']['fps'],
            'selected_source_frames':[x['frame'] for x in bundle['selected']],
            'capture_schedule':copy.deepcopy(bundle['capture_schedule']),
            'schedule_file':bundle['schedule_file'],
            'camera_order':list(CAMERAS), 'joint_names':rig.order[:],
            'skeleton_edges':[[j.parent,n] for n,j in rig.joints.items() if j.parent is not None],
            'cameras':{c:calibration(bundle['report']['fixed_cameras'][c]) for c in CAMERAS},
            'frames':[frame_truth(f,bundle['clip']['fps'],provenance) for f in bundle['selected']],
            'images':[], 'input_sha256':copy.deepcopy(bundle['input_sha256']),
            'native_checks':{}, 'render_settings':{},
            'complete_source_sequence_rendered':False, 'simulation_steps_performed':0,
            'animation_rebuilt':False, 'native_scene_saved':False,
            'limitations':LIMITATIONS[:]}
    if provenance is not None:
        result['recording_instances'] = provenance
        result['semantics']['identity'] = 'scene_instance_id; source_identity_and_recording_provenance_separate; no_detection_tracking_or_association'
        result['limitations'][0] = 'Explicit selected samples of independently recorded scene instances; no coupled dynamics.'
    if bundle.get('capture_lighting') is not None:
        from capture_lighting import CAPTURE_SCHEMA
        result['schema'] = CAPTURE_SCHEMA
        result['lighting_request_file'] = bundle['lighting_request_file']
        result['capture_lighting'] = copy.deepcopy(bundle['capture_lighting'])
        result['limitations'][5] = 'Declared lighting applied before rendering; raw images are not overlaid, cropped, resized or postprocessed.'
    if bundle.get('camera_request') is not None:
        from capture_cameras import CAPTURE_SCHEMA, order
        result['schema'] = CAPTURE_SCHEMA
        result['camera_order'] = order(bundle)
        result.pop('cameras')
        result['camera_samples'] = {}
        result['camera_request_file'] = bundle['camera_request_file']
        result['camera_request'] = copy.deepcopy(bundle['camera_request'])
        result['limitations'][0] = 'Selected original recorded states with declared time-sampled camera poses; not inferred camera motion.'
    return result


def expected_image_people(frame, camera):
    return [{'id':p['id'], 'joints':{n:project(point,camera) for n,point in p['joints_world_m'].items()}}
            for p in frame['people']]


def image_relative(name, cam, frame, *, camera_order=CAMERAS):
    output_name(cam)
    require(cam in camera_order and type(frame) is int and frame > 0, 'Unknown image camera/frame')
    return f'renders/{output_name(name)}/{cam}_{frame:06d}.png'


def png_info(path, expected_size):
    """Validate CRCs and complete bounded decompression; never call a fake PNG a render."""
    raw = Path(path).read_bytes()
    require(len(raw) <= 32*1024*1024 and raw.startswith(b'\x89PNG\r\n\x1a\n'), 'Invalid or oversized PNG')
    pos=8; chunks=[]; compressed=[]; ihdr=None; ended=False; after_idat=False; saw_idat=False
    while pos < len(raw):
        require(pos+12 <= len(raw), 'Truncated PNG chunk')
        size = struct.unpack('>I',raw[pos:pos+4])[0]; kind=raw[pos+4:pos+8]
        require(pos+size+12 <= len(raw), 'Truncated PNG payload')
        data=raw[pos+8:pos+8+size]; crc=struct.unpack('>I',raw[pos+8+size:pos+12+size])[0]
        require(zlib.crc32(kind+data)&0xffffffff == crc, 'PNG CRC mismatch')
        require(not ended, 'Trailing PNG chunks')
        if not chunks: require(kind==b'IHDR', 'PNG does not begin with IHDR')
        if kind==b'IHDR':
            require(ihdr is None and size==13, 'Invalid/repeated IHDR')
            ihdr=struct.unpack('>IIBBBBB',data)
        elif kind==b'IDAT':
            require(not after_idat, 'Noncontiguous IDAT chunks')
            compressed.append(data); saw_idat=True
        else:
            if saw_idat: after_idat=True
            if kind==b'IEND': require(size==0,'Invalid IEND'); ended=True
            elif kind[0]&32==0: require(kind==b'PLTE','Unknown critical PNG chunk')
        chunks.append(kind);pos+=size+12
    require(ended and ihdr is not None and compressed, 'Incomplete PNG')
    w,h,depth,color,compression,filtering,interlace=ihdr
    require((w,h)==tuple(expected_size),'PNG dimensions do not match calibration')
    require((depth,color,compression,filtering,interlace)==(8,2,0,0,0),'Expected noninterlaced 8-bit RGB PNG')
    length=h*(1+3*w); dec=zlib.decompressobj(); pixels=dec.decompress(b''.join(compressed),length+1)
    require(len(pixels)==length and dec.eof and not dec.unused_data and not dec.unconsumed_tail,
            'Incorrect or truncated PNG pixel stream')
    require(all(pixels[i*(1+3*w)]<=4 for i in range(h)), 'Invalid PNG filter')
    return {'width':w,'height':h,'bytes':len(raw),'sha256':sha_bytes(raw),
            'format':'PNG_RGB8','crc_and_pixel_stream_verified':True}


def geometry_counts():
    from kinematics import make_dancer
    from surface_geometry import body_capsules
    from inspection_scene import evaluate_pose
    rig=make_dancer();capsules=body_capsules(rig)
    _,surface=evaluate_pose(rig,capsules,{'root_position':[0.,0.,1.], 'local_rotations':{}})
    return {'body_primitives_checked':sum(1 if c.start==c.end else 3 for c in capsules),
            'shoe_vertices_checked':sum(len(s['vertices']) for s in surface['shoes'].values())}


def check_geometry_audit(audit, people):
    counts=geometry_counts()
    require(set(audit)==set(counts)|{'max_body_transform_error_m','max_shoe_vertex_error_m',
                                   'max_shoe_clearance_error_m'}, 'Incomplete geometry audit')
    for key, n in counts.items(): require(type(audit[key]) is int and audit[key]==n*people, 'Geometry count mismatch')
    for key,v in audit.items():
        if key.startswith('max_'):
            require(finite_number(v) and 0 <= v <= GEOMETRY_TOLERANCE_M,'Native geometry error exceeds unchanged tolerance')



def verify_frame_truth(actual, expected):
    """Source samples match exactly; derived floats have a roundoff-only budget."""
    require(isinstance(actual,dict) and set(actual)==set(expected), 'Unexpected frame-truth fields')
    for key in ('source_frame','source_sample_index','time_seconds','nominal_time_seconds'):
        require(actual[key]==expected[key], 'Source sample metadata changed: '+key)
    require(len(actual['people'])==len(expected['people']), 'Person count changed')
    for person,truth in zip(actual['people'],expected['people']):
        require(set(person)==set(truth) and person['id']==truth['id']
                and person['canonical_state']==truth['canonical_state'], 'Actual recorded state changed')
        require(person.get('recording_sample') == truth.get('recording_sample'), 'Recording sample attribution changed')
        joints=person['joints_world_m']; target=truth['joints_world_m']
        require(set(joints)==set(target), 'Wrong 3D joint labels')
        for joint,point in joints.items():
            require(isinstance(point,list) and len(point)==3 and all(finite_number(v) for v in point)
                    and math.dist(point,target[joint])<=KINEMATIC_TOLERANCE_M, '3D FK label mismatch: '+joint)
        v=person['minimum_render_surface_clearance_m']
        require(finite_number(v) and abs(v-truth['minimum_render_surface_clearance_m'])<=KINEMATIC_TOLERANCE_M,
                'Surface clearance changed')


def verify_image_people(actual, expected):
    require(isinstance(actual,list) and len(actual)==len(expected),'Wrong image person count')
    for person,truth in zip(actual,expected):
        require(set(person)==set(truth) and person['id']==truth['id'],'Image identity changed')
        require(set(person['joints'])==set(truth['joints']),'Missing image joints')
        for joint,value in person['joints'].items():
            ref=truth['joints'][joint]
            require(set(value)==set(ref),'Unknown or missing projected-joint fields')
            xy=value['pixel_xy']
            require(isinstance(xy,list) and len(xy)==2 and all(finite_number(v) for v in xy)
                    and math.dist(xy,ref['pixel_xy'])<=DERIVED_PIXEL_TOLERANCE_PX,'Projected pixel label mismatch')
            require(finite_number(value['camera_depth_m'])
                    and abs(value['camera_depth_m']-ref['camera_depth_m'])<=KINEMATIC_TOLERANCE_M,
                    'Camera depth mismatch')
            for key in ('in_image','within_clip'):
                require(type(value[key]) is bool and value[key] is ref[key],'Incorrect geometric flag')


def verify_annotations(root, manifest, bundle):
    """Recompute labels from original source and verify native witnesses and image bytes."""
    name=output_name(manifest.get('output_name'))
    expected=dataset_header(bundle,name)
    from capture_cameras import camera_at, validate_samples, order, spec_at, verify_native as verify_camera_native
    validate_samples(manifest,bundle)
    selected_cameras=order(bundle)
    for key in ('schema','status','semantics','source_manifest','inspection_report','blend_file',
                'source_sample_count','source_fps','selected_source_frames','camera_order','joint_names',
                'skeleton_edges','cameras','input_sha256','complete_source_sequence_rendered',
                'simulation_steps_performed','animation_rebuilt','native_scene_saved','limitations',
                'capture_schedule','schedule_file'):
        require(manifest.get(key)==expected.get(key), f'Annotation/source contract differs: {key}')
    require(manifest.get('recording_instances') == expected.get('recording_instances'),
            'Recording-instance provenance changed or missing')
    verify_schedule(manifest.get('capture_schedule'), expected['capture_schedule'])
    actual_frames=manifest.get('frames',[])
    require(len(actual_frames)==len(expected['frames']),'Missing geometric source samples')
    for actual,truth in zip(actual_frames,expected['frames']):verify_frame_truth(actual,truth)
    settings=manifest.get('render_settings',{})
    fixed={'engine':'BLENDER_EEVEE','resolution':[1280,720], 'percentage':100,'pixel_aspect':[1.,1.],
           'motion_blur':False, 'depth_of_field':False, 'border':False, 'crop':False,
           'compositing':False, 'sequencer':False, 'multiview':False,
           'transparent_film':False, 'format':'PNG','color_mode':'RGB','color_depth':'8',
           'samples':128, 'shadow_rays':4, 'shadow_steps':8}
    for key,value in fixed.items(): require(settings.get(key)==value, 'Unexpected render setting: '+key)
    require(isinstance(settings.get('color_management'),dict), 'Missing color management')
    checks=manifest.get('native_checks',{})
    require(checks.get('blender_version')==bundle['report']['blender_version'], 'Unqualified native engine version')
    require(checks.get('readback_source_sha256')==bundle['report']['source_sha256'], 'Wrong native source')
    require(checks.get('room',{}).get('status')=='BOX_STAGE_NATIVE_VERIFIED', 'Missing native room check')
    room=checks['room']
    require(room.get('perspective_projection_checks')==sum(len(f['people']) for f in expected['frames'])*len(CAMERAS)*len(expected['joint_names']), 'Missing native room projections')
    require(room.get('room_surfaces_checked')==6
            and room.get('room_lights_checked')==len(bundle['clip']['stage']['lighting']['positions_m']),
            'Incomplete native room/light check')
    err=room.get('maximum_projection_error_px')
    require(finite_number(err) and 0<=err<=PROJECTION_TOLERANCE_PX
            and room.get('projection_tolerance_px')==PROJECTION_TOLERANCE_PX, 'Native room projection audit failed')
    require(checks.get('inputs_unchanged') is True, 'Missing preserved-input evidence')
    audits=checks.get('frame_geometry',[])
    require(len(audits)==len(expected['frames']), 'Missing selected-frame audits')
    for expected_frame, row in zip(expected['frames'],audits):
        require(row.get('source_frame')==expected_frame['source_frame'], 'Wrong geometry audit sample')
        check_geometry_audit(row['geometry'],len(expected_frame['people']))
    images=manifest.get('images')
    ordered_keys=[(f['source_frame'],cam) for f in expected['frames'] for cam in selected_cameras]
    require(isinstance(images,list) and len(images)==len(ordered_keys),'Incomplete scheduled images')
    seen=set(); worst_native=worst_ideal=0.; projections=0; raw_bytes=0
    by_frame={f['source_frame']:f for f in expected['frames']}
    sample_snapshots={}
    for ordinal,image in enumerate(images):
        key=(image.get('source_frame'),image.get('camera_id'))
        require(key==ordered_keys[ordinal], 'Images are not in declared time-major/camera order')
        require(key not in seen and key[0] in by_frame and key[1] in selected_cameras,'Missing, duplicate or foreign image key')
        seen.add(key); frame=by_frame[key[0]];cam=camera_at(manifest,key[0],key[1])
        require(image.get('time_seconds')==frame['time_seconds'],'Original timestamp altered')
        require(image.get('path')==image_relative(name,key[1],key[0],camera_order=selected_cameras),'Image path is not bound to its camera/sample')
        info=png_info(safe_path(root,image['path']),cam['native_signature']['resolution'])
        require(image.get('file')==info,'PNG digest/size/data mismatch')
        raw_bytes+=info['bytes']
        people=expected_image_people(frame,cam)
        verify_image_people(image.get('people'),people)
        witness=image.get('native_witness',{})
        require(witness.get('active_camera')==key[1] and witness.get('source_frame')==key[0]
                and witness.get('frame_subframe')==0.,'Native frame/camera witness mismatch')
        require(witness.get('camera_signature')==cam['native_signature'], 'Camera moved or refitted')
        h=witness.get('scene_snapshot_before')
        require(isinstance(h,str) and re.fullmatch('[0-9a-f]{64}',h) and witness.get('scene_snapshot_after')==h,
                'Scene changed while rendering')
        require(key[0] not in sample_snapshots or sample_snapshots[key[0]]==h,
                'Different camera views do not share the same evaluated scene sample')
        sample_snapshots[key[0]]=h
        native=witness.get('projected_joint_pixels',{})
        require(set(native)=={p['id'] for p in people},'Missing native projected identities')
        from box_stage import project as ideal_project
        cs,rig=spec_at(bundle,frame,key[1])
        for p,truth in zip(people,frame['people']):
            require(set(native[p['id']])==set(expected['joint_names']), 'Missing native projected joints')
            for joint,value in p['joints'].items():
                xy=native[p['id']][joint]
                require(isinstance(xy,list) and len(xy)==2 and all(finite_number(x) for x in xy),'Invalid native projection')
                error=math.dist(value['pixel_xy'],xy)
                require(error<=PROJECTION_TOLERANCE_PX,'Projection differs from Blender camera calculation')
                ideal=ideal_project(truth['joints_world_m'][joint],cs,rig)
                ie=math.dist(value['pixel_xy'],ideal[:2])
                require(ie<=PROJECTION_TOLERANCE_PX,'Projection differs from independent fixed-camera specification')
                from capture_cameras import framing_margin
                if framing_margin(bundle,key[1]) is not None:
                    require(value['in_image'] and value['within_clip'],'Smoke target outside recording image/clip')
                worst_native=max(worst_native,error);worst_ideal=max(worst_ideal,ie);projections+=1
    require(seen=={(f,c) for f in manifest['selected_source_frames'] for c in selected_cameras},'Incomplete camera-frame coverage')
    from capture_lighting import verify_native as verify_capture_lighting
    verify_capture_lighting(manifest,bundle)
    verify_camera_native(manifest,bundle)
    recheck_inputs(root,bundle['input_sha256'])
    timed = bundle['capture_schedule']['presentation_fps'] is not None
    return {'status':('SAMPLED_CAMERA_SMOKE_VERIFIED' if bundle.get('camera_request') else ('FIXED_CAMERA_SEQUENCE_VERIFIED' if timed else 'FIXED_CAMERA_SMOKE_VERIFIED')),
            'scope':'selected_geometric_capture_not_visual_or_learned_acceptance',
            'capture_schedule':copy.deepcopy(bundle['capture_schedule']),
            'complete_schedule_rendered':True, 'shared_scene_snapshot_per_source_sample':True,
            'images':len(images),'source_frames':manifest['selected_source_frames'],
            'recorded_times_seconds':[f['time_seconds'] for f in expected['frames']],
            'cameras':selected_cameras,'people':len(bundle['plan']['ids']),
            'unique_3d_joint_positions':sum(len(f['people']) for f in expected['frames'])*len(expected['joint_names']),
            'image_joint_projection_checks':projections,'maximum_native_projection_error_px':worst_native,
            'maximum_ideal_rig_projection_error_px':worst_ideal,'projection_tolerance_px':PROJECTION_TOLERANCE_PX,
            'geometry_tolerance_m':GEOMETRY_TOLERANCE_M,'derived_FK_label_tolerance_m':KINEMATIC_TOLERANCE_M,
            'derived_pixel_label_tolerance_px':DERIVED_PIXEL_TOLERANCE_PX,'image_bytes':raw_bytes,
            'visibility_evaluated':False,'full_sequence_rendered':False,'inputs_unchanged':True,
            'limitations':expected['limitations'][:]}


def preview_html(manifest):
    if manifest['capture_schedule']['presentation_fps'] is not None:
        from sequence_preview import preview_html as sequence_html
        return sequence_html(manifest)
    return still_preview_html(manifest)


def still_preview_html(manifest):
    """Independent diagnostic overlay; the raw PNGs retain no markers."""
    cards=[]; by_frame={f['source_frame']:f for f in manifest['frames']}
    for image in manifest['images']:
        from capture_cameras import camera_at
        w,h=camera_at(manifest,image['source_frame'],image['camera_id'])['native_signature']['resolution']
        marks=[]
        for p in image['people']:
            if manifest.get('recording_instances') is not None:
                x,y=p['joints']['pelvis']['pixel_xy']
                marks.append(f'<text x="{x+6}" y="{y-6}" fill="white" stroke="black" stroke-width=".4" font-size="14">{html.escape(p["id"])}</text>')
            for a,b in manifest['skeleton_edges']:
                x,y=p['joints'][a]['pixel_xy'];u,v=p['joints'][b]['pixel_xy']
                marks.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}"/>')
            for joint,point in p['joints'].items():
                x,y=point['pixel_xy'];marks.append(f'<circle cx="{x}" cy="{y}" r="2"><title>{html.escape(joint)}</title></circle>')
        basename=html.escape(Path(image['path']).name)
        title=f"{image['camera_id']} · frame {image['source_frame']} · t={image['time_seconds']:.12g} s"
        cards.append(f'<article><h2>{html.escape(title)}</h2><div class="view"><img src="{basename}" alt="{html.escape(title)}">'
                     f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid meet">{"".join(marks)}</svg></div>'
                     f'<a href="{basename}">Open original {w} × {h} PNG</a></article>')
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>DanceMotion · fixed camera capture</title><style>'
            'body{margin:24px;font:16px system-ui,sans-serif;background:#111b23;color:#edf2f6}h1{font-size:26px}'
            'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}'
            'article{padding:12px;background:#1e2c37;border-radius:8px}h2{font-size:15px;font-weight:500}'
            '.view{position:relative}img{width:100%;height:auto;display:block}svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}'
            'svg line{stroke:#00e9ea;stroke-width:1}svg circle{stroke:#121212;stroke-width:.6;fill:#ffcf39}'
            'a{color:#9fddff;font-size:14px}.hide svg{display:none}p{max-width:1000px;line-height:1.5}'
            '@media(max-width:500px){main{grid-template-columns:1fr}body{margin:12px}}</style>'
            + ('<h1>Declared camera samples · original recorded world</h1>' if 'camera_request' in manifest else '<h1>Three recorded samples × four fixed cameras</h1>') +
            '<p>Recorded dancers with simulator identities. Cyan lines and gold points are geometric joint projections, '
            '<strong>not detected or visible landmarks</strong>. Hidden joint centers are still projected. '
            'The inspector is excluded. Images retain the complete fixed field of view.</p>'
            '<p><label><input id="overlay" type="checkbox" checked> Show separate geometric overlay</label></p>'
            '<main>'+''.join(cards)+'</main><script>document.getElementById("overlay").onchange=function(){'
            'document.body.classList.toggle("hide",!this.checked)};</script></html>').encode()
