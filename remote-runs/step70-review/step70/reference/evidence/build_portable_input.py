"""Freeze a portable diagnostic from actual accepted capture bytes.

This is a local release builder, not a new capture or a simulated native run.
The unchanged Step65 adapter supplies identities and original label pointers.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parent / 'step69_audit_project'
DEST = Path(__file__).resolve().parent / 'step69_package' / 'input'
sys.path.insert(0, str(ROOT / 'tools/exposure_step68'))
import dm68_common


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    assert not DEST.exists(), 'input already frozen'
    DEST.mkdir(parents=True)
    modules = dm68_common.bind_modules(ROOT)
    selected = {'synchronous': [251, 551], 'cross_phase': [412, 551]}
    cameras = ['room_NE', 'room_NW', 'room_SW', 'room_SE', 'camera_sweep_001']
    sensors, targets, annotation_assets, proof_assets, source_bindings, episodes = [], [], {}, {}, {}, []
    joint_names = skeleton_edges = None
    for name, frames in selected.items():
        case = dm68_common.case_spec(ROOT, name)
        source = json.loads((ROOT / case['source']).read_text())
        captures = [{'annotation_path': case[k],
                     'annotations': json.loads((ROOT / case[k]).read_text())}
                    for k in ('fixed_annotation', 'moving_annotation')]
        identities = modules['dm65_catalog'].identity_rows(source, captures, modules)
        proof = json.loads((ROOT / case['work'] / 'catalog_proof.json').read_text())
        proof_original = case['work'] + '/catalog_proof.json'
        proof_local = 'source_proofs/' + name + '.json'
        (DEST / proof_local).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / proof_original, DEST / proof_local)
        proof_assets[name] = {'path': proof_local, 'original_path': proof_original,
                              'sha256': sha(DEST / proof_local)}
        proof_views = {view['observation_id']: view for f in proof['frames'] for view in f['views']}
        episodes.append({'case': name, 'episode_id': identities['episode_id'],
                         'session_id': identities['session_id'],
                         'lineage_tokens': identities['lineage_tokens'],
                         'selected_source_frames': frames})
        for cap in captures:
            ann = cap['annotations']
            if joint_names is None:
                joint_names, skeleton_edges = ann['joint_names'], ann['skeleton_edges']
            assert (joint_names, skeleton_edges) == (ann['joint_names'], ann['skeleton_edges'])
            local = 'source_annotations/' + ann['output_name'] + '.json'
            (DEST / local).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / cap['annotation_path'], DEST / local)
            annotation_assets[cap['annotation_path']] = {'path': local, 'sha256': sha(DEST / local)}
            source_bindings[cap['annotation_path']] = sha(ROOT / cap['annotation_path'])
        for rel in (case['source'], case['fixed_report'], case['moving_report'],
                    case['work'] + '/catalog_proof.json', case['work'] + '/measurements.json'):
            source_bindings[rel] = sha(ROOT / rel)
        by_frame = {x['truth']['source_frame']: x for x in identities['frames']}
        for frame in frames:
            world = by_frame[frame]
            by_camera = {view['camera_id']: view for view in world['views']}
            for camera in cameras:
                view = by_camera[camera]
                im = view['image']; oid = view['observation_id']
                assert proof_views[oid]['png_sha256'] == im['file']['sha256']
                assert proof_views[oid]['complete_pose_sha256'] == next(
                    f['complete_pose_sha256'] for f in proof['frames'] if f['source_frame'] == frame)
                assert len(im['people']) == 1 and im['people'][0]['id'] == 'dancer_001'
                native = ROOT / im['path']
                assert sha(native) == im['file']['sha256']
                image_path = 'images/' + str(len(sensors) + 1).zfill(3) + '.png'
                (DEST / image_path).parent.mkdir(exist_ok=True)
                shutil.copyfile(native, DEST / image_path)
                sensors.append({'sample_id': oid, 'image_path': image_path,
                                'width': im['file']['width'], 'height': im['file']['height'],
                                'png_sha256': im['file']['sha256']})
                targets.append({'sample_id': oid,
                                'pixel_xy': [im['people'][0]['joints'][j]['pixel_xy'] for j in joint_names],
                                'case': name, 'camera_id': camera, 'source_frame': frame,
                                'timestamp_s': im['time_seconds'], 'actor_id': 'dancer_001',
                                'episode_id': identities['episode_id'], 'world_sample_id': world['world_id'],
                                'lineage_tokens': identities['lineage_tokens'],
                                'annotation_path': view['annotation_path'],
                                'image_index': view['image_index'], 'person_index': 0,
                                'original_image_path': im['path']})
                source_bindings[im['path']] = im['file']['sha256']
    assert len(sensors) == len(targets) == 20
    assert len({x['sample_id'] for x in sensors}) == 20
    assert len({x['world_sample_id'] for x in targets}) == 4
    assert len({x['episode_id'] for x in targets}) == 2
    # Each episode keeps the same two experiment ancestors. A different world or
    # recording is not a new independent source family.
    ancestors = [{t for t in x['lineage_tokens'] if t.startswith('experiment:')} for x in episodes]
    assert len(ancestors[0]) == 2 and ancestors[0] == ancestors[1]
    for rel in ('data/motion_step67/report.json', 'data/exposure_step68/report.json',
                'data/mujoco_step66/report.json', 'data/mujoco_step50/report.json'):
        source_bindings[rel] = sha(ROOT / rel)
    report68 = json.loads((ROOT / 'data/exposure_step68/report.json').read_text())
    assert report68['status'] == 'NEW_MOTION_SURFACE_EXPOSURE_VERIFIED'
    assert report68['split_assignment'] == 'unassigned' and report68['training_approved'] is False
    experiment = {
        'schema': 'dancemotion.step69.overfit_experiment.v1',
        'purpose': 'pipeline_overfit_diagnostic', 'seed': 69,
        'input_size': [640, 360], 'source_size': [1280, 720],
        'joint_names': joint_names, 'skeleton_edges': skeleton_edges,
        'steps': 2000, 'midpoint_step': 1000, 'learning_rate': 0.001,
        'fit_criteria': {'mean_error_px_at_most': 2.0, 'max_error_px_at_most': 8.0},
        'source_dataset_status': {'split_assignment': 'unassigned', 'training_approved': False,
                                  'source_family_count': 1},
        'sample_count': 20, 'world_sample_count': 4, 'source_episode_count': 2,
        'selection': selected, 'camera_order': cameras,
        'selection_reason': 'Two existing noninitial states per case and all five views; '
                            'a single frame per case made a camera-conditional constant pose too competitive.',
        'label_coordinates': 'Continuous native image-edge coordinates; origin top left, pixel center (i+0.5,j+0.5).',
        'label_normalization': 'Both x and y divided by native width 1280; no clamping or visibility mask.',
        'resize': 'Pillow bilinear resize of the whole original RGB image to 640 by 360; '
                  'edge coordinates scale by 0.5 on both axes. No target-driven crop.',
        'model_inputs': 'RGB tensor only; identifiers, frame, time, calibration and targets never enter forward().',
        'evaluation': 'Resubstitution on the same twenty fit images only; no validation or test split.',
        'source_visual_review': {'step67': 'not supplied in current handoff',
                                 'step68': 'not supplied in current handoff'},
        'no_claims': ['independent generalization', 'joint visibility', 'learned identity association',
                      'multiview fusion', 'crowd pose accuracy', 'real-camera transfer'],
    }
    write(DEST / 'experiment.json', experiment)
    write(DEST / 'sensors.json', sensors)
    write(DEST / 'targets.json', {'joint_names': joint_names, 'skeleton_edges': skeleton_edges, 'rows': targets})
    write(DEST / 'provenance.json', {
        'schema': 'dancemotion.step69.portable_input_provenance.v1',
        'source_adapter': 'unchanged tools/crowd_step65/dm65_catalog.py:identity_rows',
        'source_adapter_sha256': sha(ROOT / 'tools/crowd_step65/dm65_catalog.py'),
        'original_annotations': annotation_assets, 'original_catalog_proofs': proof_assets, 'episodes': episodes,
        'source_bindings_sha256': source_bindings,
        'common_experiment_ancestors': sorted(ancestors[0]),
        'step68_return_archive_sha256': 'ed925baeeeaaf01669b9cee5a7f5d39932567d20377e98edf94bd0cc76e50735',
        'step67_return_archive_sha256': 'df78b6cfb78274211094a808140007e4072d52732d39f71899df7073dddb8e53',
        'native_blend_bytes_included': False, 'new_rendering': False, 'new_physics': False,
        'surface_exposure_is_not_used_as_joint_visibility': True,
    })
    print(json.dumps({'status': 'PORTABLE_INPUTS_FROZEN_FROM_ACTUAL_CAPTURES',
                      'images': len(sensors), 'image_bytes': sum((DEST / s['image_path']).stat().st_size for s in sensors),
                      'targets': 20 * 32, 'source_family_count': 1, 'output': str(DEST)}, indent=2))


if __name__ == '__main__':
    main()
