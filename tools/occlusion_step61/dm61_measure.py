"""Only missing-camera exposure is newly measured; prior observations stay referenced."""
from dm61_common import *


def measured_views(root, data, modules, ann, progress=False):
    io = modules['dm55_io']
    session = next(iter(data['prior_catalog'].supervision['sessions']))
    stream = io.object_id('stream', [session, CAMERA])
    require([im['source_frame'] for im in ann['images']] == list(MISSING_FRAMES), 'Wrong new measurement frames')
    for f, image in zip(MISSING_FRAMES, ann['images']):
        require(image['camera_id'] == CAMERA and image['time_seconds'] == data['frames'][f]['truth']['time_seconds'], 'Wrong camera/time')
        frame = data['frames'][f]
        vid = io.object_id('view', [frame['world_id'], CAMERA])
        oid = io.object_id('obs', [stream, image['time_seconds'], image['file']['sha256']])
        calibration = ann['camera_samples'][str(f)][CAMERA]
        ev = modules['dm60_common'].load_frame(root, data, modules, f)
        snap = modules['dm54_geometry'].snapshot_from_evidence(ev)
        require(snap == image['native_witness']['original_snapshot_before'] ==
                image['native_witness']['original_snapshot_after'], 'Retained meshes differ from newly rendered scene')
        view = {'id': vid, 'observation_id': oid, 'camera_id': CAMERA, 'camera': calibration, 'image': image}
        record = modules['dm59_measure'].measure_frame(frame, [view], ev, data['material_plan'], modules)
        if progress:
            print(f'STEP61_MEASURED_MISSING_VIEW frame={f} joint_rays=64 surface_rays={len(data["material_plan"]["samples"])}', flush=True)
        yield f, record


def measure(root, data, modules, ann):
    samples = []
    for f, record in measured_views(root, data, modules, ann, True):
        rel = WORK + f'/evidence_{f:06d}.json'
        publish(safe(root, rel, False), record)
        old = data['mesh_records'][f]
        samples.append({'source_frame': f, 'time_seconds': record['time_seconds'],
                        'evidence_file': rel, 'evidence_sha256': sha(safe(root, rel)),
                        'reused_mesh_file': old['mesh_file'], 'reused_mesh_sha256': old['mesh_sha256']})
    result = summary(samples, data)
    publish(safe(root, WORK + '/measurements.json', False), result)
    return result


def summary(samples, data):
    return {'schema': 'dancemotion.step61.missing_view_measurements.v1', 'status': 'MISSING_OCCLUSION_VIEWS_MEASURED',
            'samples': samples, 'new_joint_queries': len(MISSING_FRAMES) * 64,
            'new_surface_queries': len(MISSING_FRAMES) * len(data['material_plan']['samples']),
            'reused_fixed_views': 100, 'reused_occlusion_views': 3, 'native_mesh_extractions': 0,
            'interpolation': 'none', 'complete_targets_retained': True, 'learned_inference': False}


def recheck_measurements(root, data, modules, ann):
    actual = read(root, WORK + '/measurements.json')
    require([s['source_frame'] for s in actual['samples']] == list(MISSING_FRAMES), 'Incomplete measurement inventory')
    for index, (f, record) in enumerate(measured_views(root, data, modules, ann)):
        row = actual['samples'][index]
        old = data['mesh_records'][f]
        rel = WORK + f'/evidence_{f:06d}.json'
        require(row == {'source_frame': f, 'time_seconds': record['time_seconds'], 'evidence_file': rel,
                        'evidence_sha256': sha(safe(root, rel)), 'reused_mesh_file': old['mesh_file'],
                        'reused_mesh_sha256': old['mesh_sha256']}, 'Detached measurement or mesh reference')
        modules['dm54_geometry'].close_records(read(root, rel), record)
        print(f'STEP61_NEAREST_HIT_RECHECK {index+1}/22 frame={f}', flush=True)
    require(actual == summary(actual['samples'], data), 'Measurement scope changed')
    return actual
