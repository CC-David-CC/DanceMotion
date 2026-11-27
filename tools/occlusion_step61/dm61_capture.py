"""Verify the new sparse native batch using the existing capture verifier."""
from dm61_common import *


def verify_batch(root, modules, data, bundle=None):
    core = modules['capture_core']
    rel = 'data/' + CAPTURE + '/annotations.json'
    ann = read(root, rel)
    require(read(root, SCHEDULE) == work_request(root), 'Capture-work request changed')
    require(ann['selected_source_frames'] == list(MISSING_FRAMES) and ann['camera_order'] == [CAMERA], 'Wrong missing-image grid')
    require(ann['camera_request_file'] == REQUEST and ann['schedule_file'] == SCHEDULE, 'Detached capture requests')
    require(ann['input_sha256'].get(REQUEST) == sha(safe(root, REQUEST)), 'Trajectory hash changed')
    require(ann['input_sha256'].get(SCHEDULE) == sha(safe(root, SCHEDULE)), 'Work hash changed')
    require(ann['capture_schedule']['presentation_fps'] is None, 'Sparse work is not a regularly timed video')
    require(len(ann['frames']) == len(ann['images']) == 22, 'Missing or extra captures')
    if bundle is None:
        bundle = core.bind_inputs(root, INSPECTION, schedule_file=SCHEDULE, camera_request_file=REQUEST)
    result = core.verify_annotations(root, ann, bundle)
    saved = read(root, 'data/' + CAPTURE + '/report.json')
    require(all(saved.get(k) == v for k, v in result.items()), 'Native capture report differs from recheck')
    require(saved['annotations_sha256'] == sha(safe(root, rel)), 'Capture report detached from annotations')
    preview = core.preview_html(ann)
    require(ann['preview']['path'] == 'renders/' + CAPTURE + '/index.html' and
            ann['preview']['sha256'] == digest(preview) and
            safe(root, ann['preview']['path']).read_bytes() == preview, 'Capture preview changed')
    smoke = data['smoke']
    require(ann['render_settings'] == smoke['render_settings'] == data['render_settings'], 'Appearance changed')
    require(ann['recording_instances'] == smoke['recording_instances'] == read(root, BASE)['recording_instances'], 'Motion provenance changed')
    old = {s['source_frame']: s for s in smoke['native_checks']['camera_addition']['samples']}
    new = {s['source_frame']: s for s in ann['native_checks']['camera_addition']['samples']}
    require(len(new) == len(old) == 25 and sorted(new) == sorted(old) == list(FRAMES), 'Path audit coverage changed')
    for f, row in new.items():
        original = old[f]
        require(row['time_seconds'] == original['time_seconds'] and
                row['original_snapshot'] == original['original_snapshot'] and
                row['materials'] == original['materials'], 'Scene changed between batches')
        modules['capture_cameras'].check_signature(row['sampled_cameras'][CAMERA]['native_signature'],
                                                   original['sampled_cameras'][CAMERA]['native_signature'])
    return ann, result
