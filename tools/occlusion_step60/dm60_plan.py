"""Qualify a fixed camera recipe against accepted meshes before RGB work."""
from __future__ import annotations
import copy
from dm60_common import *


def request_bundle(root, data, modules):
    report = read(root, INSPECTION)
    clip = read(root, report['source_manifest'])
    b = {'root': root, 'clip': clip, 'report': report, 'report_relative': INSPECTION,
         'source_relative': report['source_manifest'],
         'selected': [clip['frames'][f-1] for f in FRAMES],
         'input_sha256': {INSPECTION: sha(safe(root, INSPECTION))}}
    b['camera_request'] = modules['capture_cameras'].validate_request(camera_request(), b)
    require(b['camera_request']['camera_order'] == [CAMERA], 'Wrong new camera')
    require(b['camera_request']['added_cameras'][0]['id'] == CAMERA, 'Wrong trajectory identity')
    return b


def validate_transition(new_rows, fixed_rows, design=None):
    """Every locked sample must satisfy its own transition and donor evidence."""
    d = recipe() if design is None else design
    frames = d['frames']
    require(list(new_rows) == frames and list(fixed_rows) == frames, 'Transition clock incomplete or reordered')
    require(len({w['sample_id'] for w in d['witnesses']}) == len(d['witnesses']) > 0, 'Duplicate/empty witness set')
    results = []
    for w in d['witnesses']:
        sid, donor = w['sample_id'], w['fixed_donor']
        rows = [new_rows[f][sid] for f in frames]
        require([r['state'] for r in rows] == d['required_states'], 'Required exposed/other-person/exposed transition absent: ' + sid)
        hit = rows[1]['hit']
        require(hit is not None and hit['owner_id'] == d['blocking_owner'], 'Wrong obstruction owner: ' + sid)
        require(hit['distance_before_target_m'] >= d['minimum_blocking_distance_before_target_m'], 'Obstruction is only an endpoint boundary')
        for f in frames:
            r = fixed_rows[f][donor][sid]
            require(r['state'] == 'exposed_sample', 'Complementary camera does not expose locked sample: ' + sid)
            require(r['hit']['owner_id'] == d['target_owner'], 'Donor hit is not the target owner')
        require(all(r['hit']['owner_id'] == d['target_owner'] for r in (rows[0], rows[2])), 'Exposed endpoint owner differs')
        results.append({'sample_id': sid, 'target_owner': d['target_owner'], 'blocking_owner': d['blocking_owner'],
                        'fixed_donor': donor, 'states': [r['state'] for r in rows],
                        'blocking_distance_before_target_m': hit['distance_before_target_m']})
    return results


def witness_trace(root, data, modules, calibrations=None, progress=False):
    """One evaluated geometry per saved instant, reused across every query."""
    material = data['material_plan']; measure = modules['dm59_measure']; g = modules['dm54_geometry']
    cams = modules['capture_cameras']; core = modules['capture_core']; design = recipe()
    b = request_bundle(root, data, modules)
    new_rows, fixed_rows, trace = {}, {}, []
    for f in PATH_FRAMES:
        ev = load_frame(root, data, modules, f)
        ge = g.world_geometry(ev, ev['registry'])
        ix = measure.SurfaceIndex(ge, modules['mesh_rays'])
        points = measure.material_points(ev, ge, material)
        frame = data['frames'][f]
        cal = (core.calibration(cams.planned_signature(b, frame['source'], CAMERA))
               if calibrations is None else calibrations[f])
        cams.check_signature(cal['native_signature'], cams.planned_signature(b, frame['source'], CAMERA))
        require(cal == core.calibration(cal['native_signature']), 'Inconsistent sampled calibration')
        mobile, donors = {}, {}
        for w in design['witnesses']:
            sid = w['sample_id']; target = material['samples'][sid]
            require(target['owner_id'] == design['target_owner'], 'Locked target is another dancer')
            p = points[sid]
            mobile[sid] = measure.surface_exposure(p['point_world_m'], p['triangle_index'], cal, target, ge, ix, g)
            if f in FRAMES:
                donor = w['fixed_donor']
                view = next(data['views'][vid] for vid in data['byframe'][f] if data['views'][vid]['camera_id'] == donor)
                d = measure.surface_exposure(p['point_world_m'], p['triangle_index'], view['camera'], target, ge, ix, g)
                old = read(root, PRIOR + f'/evidence_{f:06d}.json')['views'][view['id']]['surface_samples'][sid]
                g.close_records(d, old)
                donors.setdefault(donor, {})[sid] = d
        trace.append({'source_frame': f, 'time_seconds': frame['truth']['time_seconds'],
                      'sample_states': {s: r['state'] for s, r in mobile.items()},
                      'rgb_captured_for_new_view': f in FRAMES})
        if f in FRAMES:
            new_rows[f], fixed_rows[f] = mobile, donors
        if progress and (f in FRAMES or (f-701)//4 % 5 == 0):
            print(f'STEP60_PATH_WITNESSES frame={f} sampled_camera_pose=True', flush=True)
    result = validate_transition(new_rows, fixed_rows)
    return {'scope': 'Saved-sample geometry; only three instants receive new RGB. Not continuous visibility certification.',
            'trace': trace, 'locked_witnesses': result, 'selected_new_view_records': new_rows,
            'complementary_fixed_records': fixed_rows}


def qualification(root, data, modules, progress=False):
    b = request_bundle(root, data, modules)
    saved = [b['clip']['frames'][f-1] for f in PATH_FRAMES]
    bounds = modules['capture_cameras'].sampled_clearance(b, saved)
    evidence = witness_trace(root, data, modules, progress=progress)
    return {'schema': 'dancemotion.step60.planned_occlusion.v1',
            'status': 'COPIED_MESH_OCCLUSION_PATH_QUALIFIED',
            'camera_request_sha256': digest(encoded(camera_request())), 'design': recipe(),
            'source_frames': list(FRAMES), 'path_check_frames': list(PATH_FRAMES),
            'framing_and_clearance': bounds, **evidence,
            'new_rgb_images': 3, 'reused_fixed_rgb_images': 12,
            'source_replacements': [], 'physics_steps': 0, 'native_new_camera_rendered': False,
            'interpretation': 'Pre-render geometric design qualification from retained native meshes; not new RGB or learned evidence.'}
