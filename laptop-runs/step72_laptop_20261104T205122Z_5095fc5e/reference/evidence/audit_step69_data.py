#!/usr/bin/env python3
"""Audit Step69's portable data against genuine earlier source artifacts.

Real NumPy/Pillow decoding and negative data checks run here. Torch is not
available in this environment; coordinate arithmetic is checked with the actual
NumPy normalization expression extracted from the source, while tensor/model
execution remains explicitly untested.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image


def require(value, message):
    if not value:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    Path(path).write_bytes(encode(value) + b'\n')


def main(package, project, output):
    package, project, output = package.resolve(), project.resolve(), output.resolve()
    source_hashes = {name: sha(package / name) for name in ('dm69_data.py', 'dm69_model.py', 'dm69_train.py')}
    sys.path.insert(0, str(package))
    import dm69_data as data_module
    require(importlib.util.find_spec('torch') is None, 'Update audit scope: Torch is now available')
    input_root = package / 'input'
    bindings_before = data_module.input_bindings(input_root)
    data = data_module.decode(input_root)
    exp, rows, sensors = data['experiment'], data['rows'], data['sensors']
    selected = {'synchronous': [251, 551], 'cross_phase': [412, 551]}
    require(exp['selection'] == selected and exp['camera_order'] == [
        'room_NE', 'room_NW', 'room_SW', 'room_SE', 'camera_sweep_001'], 'Wrong frozen selection')
    require(data['images'].dtype == np.uint8 and data['targets_xy'].dtype == np.float64,
            'Unexpected decoder dtypes')

    # Reuse the actual unchanged prior identity adapter, never a rewritten
    # imitation of its episode/world/observation identity rules.
    sys.path.insert(0, str(project / 'tools/exposure_step68'))
    import dm68_common as common
    modules = common.bind_modules(project)
    identities = {}
    original_views = {}
    for name in selected:
        case = common.case_spec(project, name)
        source = common.read(project, case['source'])
        captures = [{'annotation_path': case[part + '_annotation'],
                     'annotations': common.read(project, case[part + '_annotation'])}
                    for part in ('fixed', 'moving')]
        identity = modules['dm65_catalog'].identity_rows(source, captures, modules)
        identities[name] = identity
        for frame in identity['frames']:
            for view in frame['views']:
                original_views[(name, frame['truth']['source_frame'], view['camera_id'])] = (frame, view)
    provenance = data['provenance']
    require(provenance['source_adapter_sha256'] == sha(project / 'tools/crowd_step65/dm65_catalog.py'),
            'Source adapter hash differs')
    for relative, expected in provenance['source_bindings_sha256'].items():
        require(sha(project / relative) == expected, 'Source provenance hash differs: ' + relative)
    for original, asset in provenance['original_annotations'].items():
        require((input_root / asset['path']).read_bytes() == (project / original).read_bytes(),
                'Portable original annotations differ from genuine Step67 return bytes')
    require(set(provenance['original_catalog_proofs']) == set(selected), 'Missing original Catalog proof copies')
    for case, asset in provenance['original_catalog_proofs'].items():
        require((input_root / asset['path']).read_bytes() == (project / asset['original_path']).read_bytes(),
                'Portable Catalog proof differs from genuine Step68 return bytes')
    episode_rows = {row['case']: row for row in provenance['episodes']}
    for case, identity in identities.items():
        episode = episode_rows[case]
        require(episode['episode_id'] == identity['episode_id']
                and episode['session_id'] == identity['session_id']
                and episode['lineage_tokens'] == identity['lineage_tokens']
                and episode['selected_source_frames'] == selected[case], 'Episode/source-family identity changed')
    ancestry = [{t for t in identity['lineage_tokens'] if t.startswith('experiment:')}
                for identity in identities.values()]
    require(ancestry[0] == ancestry[1] == set(provenance['common_experiment_ancestors'])
            and len(ancestry[0]) == 2, 'The two captures are not in their recorded common source family')
    require(provenance['surface_exposure_is_not_used_as_joint_visibility'] is True,
            'Surface probes were substituted for joint-visibility labels')
    require(provenance['native_blend_bytes_included'] is False
            and provenance['new_physics'] is False and provenance['new_rendering'] is False,
            'Unexpected input-generation claims')
    image_proofs = []
    for index, (row, sensor) in enumerate(zip(rows, sensors)):
        frame, view = original_views[(row['case'], row['source_frame'], row['camera_id'])]
        identity = identities[row['case']]
        image = view['image']
        require(row['sample_id'] == sensor['sample_id'] == view['observation_id']
                and row['world_sample_id'] == frame['world_id']
                and row['episode_id'] == identity['episode_id']
                and row['lineage_tokens'] == identity['lineage_tokens'], 'Portable identity differs from shared Catalog')
        require(row['annotation_path'] == view['annotation_path'] and row['image_index'] == view['image_index']
                and row['person_index'] == 0 and row['actor_id'] == 'dancer_001', 'Original target pointer changed')
        require(row['timestamp_s'] == frame['truth']['time_seconds'], 'Original timestamp changed')
        require((input_root / sensor['image_path']).read_bytes() == (project / image['path']).read_bytes(),
                'Portable PNG differs from actual original bytes')
        require(encode(row['pixel_xy']) == encode([image['people'][0]['joints'][name]['pixel_xy']
                                                 for name in exp['joint_names']]),
                'Portable target values or ordering differ from original annotation')
        require(encode(data['targets_xy'][index].tolist()) == encode(row['pixel_xy']),
                'Decoder altered finite native-pixel targets')
        with Image.open(project / image['path']) as im:
            expected = np.asarray(im.resize((640, 360), Image.Resampling.BILINEAR), dtype=np.uint8)
        require(np.array_equal(expected, data['images'][index]),
                'Whole-image decode/resize differs from the actual original PNG')
        image_proofs.append({'sample_id': row['sample_id'], 'case': row['case'], 'source_frame': row['source_frame'],
                             'camera_id': row['camera_id'], 'original_image_path': image['path'],
                             'png_sha256': sensor['png_sha256'],
                             'decoded_rgb_sha256': hashlib.sha256(expected.tobytes()).hexdigest(),
                             'target_xy_sha256': hashlib.sha256(encode(row['pixel_xy'])).hexdigest()})
    require(len(rows) == 20 and len({r['world_sample_id'] for r in rows}) == 4
            and len({r['episode_id'] for r in rows}) == 2, 'Wrong portable observation/world inventory')

    # Exercise actual coordinate normalization expression without inventing a
    # fake Torch module. Forward execution and tensor conversion are not tested.
    train_tree = ast.parse((package / 'dm69_train.py').read_text())
    functions = {n.name: n for n in train_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    target_assignment = next(n for n in ast.walk(functions['load_tensors'])
                             if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'target'
                                                                 for t in n.targets))
    numpy_calls = [n for n in ast.walk(target_assignment.value) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                   and n.func.value.id == 'np' and n.func.attr == 'ascontiguousarray']
    require(len(numpy_calls) == 1, 'Unknown target normalization expression')
    normalization = numpy_calls[0]
    require(ast.unparse(normalization.args[0]) == "labels / float(exp['source_size'][0])"
            and [(k.arg, ast.unparse(k.value)) for k in normalization.keywords] == [('dtype', 'np.float32')],
            'Target normalization changed')
    norm_code = compile(ast.Expression(normalization), '<actual Step69 NumPy normalization>', 'eval')
    normalized = eval(norm_code, {'np': np, 'labels': data['targets_xy'], 'exp': exp})
    roundtrip = normalized.astype(np.float64) * exp['source_size'][0]
    quantization_error = float(np.max(np.abs(roundtrip - data['targets_xy'])))
    require(normalized.dtype == np.float32 and quantization_error < 0.0001,
            'Float32 target quantization unexpectedly large')
    inverse_assignment = next(n for n in ast.walk(functions['prediction_record'])
                              if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'native'
                                                                  for t in n.targets))
    require(ast.unparse(inverse_assignment.value) == 'pred_norm.detach().cpu().to(torch.float64) * source_width',
            'Prediction-to-native-pixel conversion changed')
    special = np.array([[-31.25, -17.5], [0.0, 0.0], [0.5, 0.5], [640.0, 360.0],
                        [1279.5, 719.5], [1280.0, 720.0], [1291.25, 743.5]], dtype=np.float64)
    special_norm = eval(norm_code, {'np': np, 'labels': special, 'exp': exp})
    special_recovered = special_norm.astype(np.float64) * exp['source_size'][0]
    require(float(np.max(np.abs(special_recovered - special))) < 0.0001
            and special_norm[0, 0] < 0 and special_norm[-1, 0] > 1
            and special_norm[-1, 1] > 720 / 1280, 'Coordinate mapping clamped off-canvas values')
    resized_edges = special * np.array([640 / 1280, 360 / 720])
    require(np.array_equal(resized_edges * 2, special), 'Whole-frame edge coordinates gained an offset')
    require(np.array_equal(special / 1280, resized_edges / 640),
            'Native-width and resized-width coordinates disagree')
    delta = np.array([3., 4.])
    require(float(np.linalg.norm(delta)) == 5.0
            and abs(float(np.mean((delta / 1280) ** 2)) * 2 * 1280**2 - 25) < 1e-12,
            'Normalized loss is not isotropic native-pixel error')
    metric_probe = data_module.calculate_metrics(data['targets_xy'] + delta, data['targets_xy'],
                                                exp['joint_names'], rows)
    require(metric_probe['joint_observations'] == 640 and metric_probe['mean_error_px'] == 5
            and metric_probe['max_error_px'] == 5 and metric_probe['mean_squared_euclidean_error_px2'] == 25,
            'Native-pixel metric did not preserve the 3/4/5 error control')
    require(data_module.calculate_metrics(data['targets_xy'], data['targets_xy'], exp['joint_names'], rows)
            ['max_error_px'] == 0, 'Identity metric is not zero')

    # All mutations are made to one disposable copy owned by this audit.
    negatives = []
    review_findings = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='negative_', dir=output.parent) as temporary:
        fixture = Path(temporary) / 'input'
        shutil.copytree(input_root, fixture)
        originals = {path.relative_to(fixture).as_posix(): path.read_bytes()
                     for path in fixture.rglob('*') if path.is_file()}

        def reset():
            for relative, raw in originals.items():
                path = fixture / relative
                if path.is_symlink():
                    path.unlink()
                path.write_bytes(raw)

        def reject(name, mutate):
            reset()
            mutate(fixture)
            try:
                data_module.validate(fixture)
            except (ValueError, KeyError, TypeError) as exc:
                negatives.append({'name': name, 'rejected': True, 'exception': type(exc).__name__, 'reason': str(exc)})
            else:
                raise AssertionError('Corrupt portable input was accepted: ' + name)

        def edit(relative, change):
            def mutate(root):
                value = read(root / relative)
                change(value)
                write(root / relative, value)
            return mutate

        def swap_target(value):
            value['rows'][0]['pixel_xy'], value['rows'][5]['pixel_xy'] = value['rows'][5]['pixel_xy'], value['rows'][0]['pixel_xy']

        reject('cross_frame_target_swap', edit('targets.json', swap_target))
        reject('left_right_joint_swap', edit('targets.json', lambda v: v['rows'][0]['pixel_xy'].__setitem__(6, v['rows'][0]['pixel_xy'][11])))
        reject('PNG_byte_tamper', lambda root: (root / 'images/001.png').write_bytes(b'broken' + originals['images/001.png']))
        def duplicate_ids(root):
            s, t = read(root / 'sensors.json'), read(root / 'targets.json')
            s[1]['sample_id'] = s[0]['sample_id']
            t['rows'][1]['sample_id'] = t['rows'][0]['sample_id']
            write(root / 'sensors.json', s); write(root / 'targets.json', t)
        reject('duplicate_associated_observation_ID', duplicate_ids)
        reject('duplicate_image_path', edit('sensors.json', lambda v: v[1].__setitem__('image_path', v[0]['image_path'])))
        reject('path_traversal', edit('sensors.json', lambda v: v[0].__setitem__('image_path', '../outside.png')))
        def symlink_image(root):
            path = root / 'images/001.png'; path.unlink(); path.symlink_to(input_root / 'images/001.png')
        reject('symlink_image', symlink_image)
        reject('missing_image', lambda root: (root / 'images/001.png').unlink())
        reject('calibration_in_sensor_metadata', edit('sensors.json', lambda v: v[0].__setitem__('camera_matrix', [[1, 0], [0, 1]])))
        reject('dropped_joint_target', edit('targets.json', lambda v: v['rows'][0]['pixel_xy'].pop()))
        reject('stale_sensor_dimensions', edit('sensors.json', lambda v: v[0].__setitem__('height', 719)))
        reject('invented_independent_source_family', edit('experiment.json', lambda v: v['source_dataset_status'].__setitem__('source_family_count', 2)))
        reject('reordered_target_rows', edit('targets.json', lambda v: v['rows'].reverse()))
        reject('original_annotation_byte_tamper', lambda root: (root / 'source_annotations/capture_step67_synchronous_fixed.json').write_bytes(b'{}'))
        reject('nonfinite_target_coordinate', lambda root: (root / 'targets.json').write_text(
            originals['targets.json'].decode().replace('640.0904302451996', 'NaN', 1)))
        reject('duplicate_JSON_key', lambda root: (root / 'experiment.json').write_text(
            '{"purpose":"pipeline_overfit_diagnostic",' + originals['experiment.json'].decode().lstrip()[1:]))
        def swap_associated_ids(root):
            s, t = read(root / 'sensors.json'), read(root / 'targets.json')
            s[0]['sample_id'], s[5]['sample_id'] = s[5]['sample_id'], s[0]['sample_id']
            t['rows'][0]['sample_id'], t['rows'][5]['sample_id'] = t['rows'][5]['sample_id'], t['rows'][0]['sample_id']
            write(root / 'sensors.json', s); write(root / 'targets.json', t)
        reject('unique_but_wrong_associated_observation_IDs', swap_associated_ids)
        def swap_proof_sources(value):
            proofs = value['original_catalog_proofs']
            proofs['synchronous'], proofs['cross_phase'] = proofs['cross_phase'], proofs['synchronous']
        reject('valid_original_Catalog_proof_bound_to_wrong_episode', edit('provenance.json', swap_proof_sources))
        reset()
        t = read(fixture / 'targets.json')
        t['rows'][0]['world_sample_id'], t['rows'][5]['world_sample_id'] = t['rows'][5]['world_sample_id'], t['rows'][0]['world_sample_id']
        write(fixture / 'targets.json', t)
        try:
            data_module.validate(fixture)
        except (ValueError, KeyError, TypeError) as exc:
            metadata_swap_rejected = True
            negatives.append({'name': 'world_ID_swap_preserving_unique_count', 'rejected': True,
                              'exception': type(exc).__name__, 'reason': str(exc)})
        else:
            metadata_swap_rejected = False
            raise AssertionError('World-ID-only swap preserving four unique worlds was accepted')

    baselines = data_module.baselines(data)
    require(data_module.input_bindings(input_root) == bindings_before, 'Audit changed or raced with original inputs')
    require({name: sha(package / name) for name in source_hashes} == source_hashes,
            'Implementation changed during this audit')
    require('torch' not in sys.modules and 'bpy' not in sys.modules and 'mujoco' not in sys.modules,
            'Unexpected engine import')
    report = {
        'schema': 'dancemotion.step69.actual_data_and_coordinate_audit.v1',
        'status': 'ACTUAL_PORTABLE_RGB_AND_TARGETS_VERIFIED',
        'source_hashes': source_hashes, 'input_bindings_sha256': bindings_before,
        'source_binding_file_count': len(provenance['source_bindings_sha256']),
        'original_annotation_copies_byte_exact': 4, 'original_PNG_copies_byte_exact': 20,
        'original_Catalog_proof_copies_byte_exact': 2,
        'whole_frame_decoded_arrays_exact': 20,
        'selected_frames': selected, 'camera_order': exp['camera_order'],
        'observations': 20, 'world_samples': 4, 'source_episodes': 2, 'related_source_families': 1,
        'joint_count': 32, 'joint_observations': 640, 'native_xy_scalar_values': 1280,
        'source_identity_adapter': 'unchanged dm65_catalog.identity_rows',
        'all_actual_ids_match_shared_Catalog': True,
        'sensor_fields': sorted(sensors[0]),
        'privileged_metadata_is_separate_from_RGB_array': True,
        'visibility_mask_applied': False, 'target_crop_applied': False,
        'input_image_shape_NHWC': list(data['images'].shape), 'native_target_shape_NJC': list(data['targets_xy'].shape),
        'maximum_float32_normalization_roundtrip_error_native_px': quantization_error,
        'off_canvas_coordinate_controls': special.tolist(),
        'off_canvas_controls_remain_unclamped': True,
        'reciprocal_edge_resize_controls': True,
        'actual_training_NumPy_normalization_expression_checked': ast.unparse(normalization),
        'actual_prediction_inverse_expression_statically_checked': ast.unparse(inverse_assignment.value),
        'native_pixel_error_3_4_5_control': True,
        'negative_controls': negatives, 'negative_control_count': len(negatives),
        'metadata_only_world_swap_rejected_by_validate_alone': metadata_swap_rejected,
        'review_findings': review_findings,
        'baselines': baselines, 'image_proofs': image_proofs,
        'torch_available': False, 'model_or_training_executed': False,
        'runtime_scope': 'Real NumPy and Pillow; actual original PNG/annotation/identity reads. No fake Torch module and no native engine execution.',
        'source_dataset_status': exp['source_dataset_status'],
        'visual_approval_granted': False,
    }
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(report['status'], flush=True)
    print('negative_controls', len(negatives), 'review_findings', len(review_findings), flush=True)
    print('REPORT', output, 'SHA256', sha(output), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.package, args.project, args.output)
