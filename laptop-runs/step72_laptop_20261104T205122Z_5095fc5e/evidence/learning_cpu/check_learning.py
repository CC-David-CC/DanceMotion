"""Bounded CPU release checks; this does not run a Step72 experiment.

Actual optimizer updates use the original twenty Step69 RGB images and labels.
Synthetic identifiers are used only to test schedule/metric bookkeeping.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

def reject(call, description):
    try:
        call()
    except (ValueError, RuntimeError) as exc:
        return {'rejected': True, 'description': description, 'message': str(exc)}
    raise AssertionError('Invalid condition was accepted: ' + description)


def main(root, output):
    ROOT, OUTPUT = Path(root).resolve(), Path(output).resolve()
    if OUTPUT.is_relative_to(ROOT):
        raise ValueError('Use a new output directory outside the immutable bundle')
    sys.path.insert(0, str(ROOT))
    import dm72_learning as learning
    from dm72_worker import run_iterations
    import numpy as np
    import torch
    OUTPUT.mkdir(exist_ok=False)
    (OUTPUT / 'results').mkdir()
    reference = learning.bind_reference(ROOT)
    exp = learning.experiment(ROOT)
    device, runtime = reference.train.setup_runtime('cpu')
    original, old_images, old_targets = reference.train.load_tensors(reference.root / 'input', device)
    rows = []
    for row, sensor in zip(original['rows'], original['sensors']):
        rows.append({'sample_id': row['sample_id'], 'case_id': row['case'],
                     'camera_id': row['camera_id'], 'source_frame': row['source_frame'],
                     'source_time_s': row['timestamp_s'], 'world_state_id': row['world_sample_id'],
                     'image_path': 'reference/input/' + sensor['image_path'],
                     'image_sha256': sensor['png_sha256'], 'pixel_xy': row['pixel_xy'],
                     'role': 'training', 'narrow_fit': True, 'nearest_training_pose_rms_m': None})
    raw, labels = learning.decode_rows(ROOT, rows)
    images, targets = learning.tensors_from_arrays(raw, labels, device)
    assert np.array_equal(raw, original['images']) and np.array_equal(labels, original['targets_xy'])
    assert torch.equal(images, old_images) and torch.equal(targets, old_targets)
    source_path = ROOT / exp['source_checkpoint']
    assert learning.sha(source_path) == learning.SOURCE_SHA256
    source = reference.train.load_checkpoint(source_path,
        bindings=reference.train.input_bindings(reference.root / 'input'),
        code=reference.train.implementation_bindings(), sample_ids=[r['sample_id'] for r in rows], step=2000)
    source_state_before = learning.state_digest({'model': source['model_state'], 'adam': source['optimizer_state']})
    model = reference.model.build_model().to(device)
    model.load_state_dict(source['model_state'])
    optimizer = reference.train.optimizer_for(model)
    optimizer.load_state_dict(copy.deepcopy(source['optimizer_state']))
    reference.train.compare_tree(source['model_state'], model.state_dict(), atol=0.0, rtol=0.0)
    reference.train.compare_tree(source['optimizer_state'], optimizer.state_dict(), atol=0.0, rtol=0.0)
    torch.set_rng_state(source['rng_state']['cpu'].cpu())
    schedule = {'schema': 'dancemotion.step72.cpu_component_schedule.v1',
                'scope': 'Original20 only; three real updates; not a production schedule',
                'sample_ids': [row['sample_id'] for row in rows]}
    learning.write_json(OUTPUT / 'results/schedule.json', schedule)
    ctx = SimpleNamespace(root=OUTPUT, reference=reference, experiment=exp, branch='narrow',
        device=device, runtime=runtime, rows=rows, sample_ids=[row['sample_id'] for row in rows],
        raw=raw, labels=labels, images=images, targets=targets, model=model, optimizer=optimizer,
        source=source, schedule=schedule, schedule_sha256=learning.sha(OUTPUT / 'results/schedule.json'),
        batch_indices=torch.arange(20).repeat(2000, 1), completed_updates=0,
        bindings={'scope': 'bounded_CPU_component_check_only'},
        tensor_bindings=learning.input_tensor_bindings(raw, labels, images, targets),
        initial_state={'scope': 'real_source_model_and_Adam_equal_zero_tolerance'})
    prediction_before = learning.predict_batched(reference, model, images)
    source_gap = float(np.max(np.abs(learning.native_xy(prediction_before)
                                     - learning.native_xy(source['prediction_normalized']))))
    assert source_gap <= learning.READBACK_ATOL_PX
    first_update = run_iterations(ctx, 3)
    assert ctx.completed_updates == 3
    learning.validate_adam(optimizer.state_dict(), model, 2003)
    prediction_after = learning.predict_batched(reference, model, images)
    partial = learning.checkpoint_record(ctx, prediction_after, 2003)
    receipt = reference.train.save_checkpoint(OUTPUT / 'actual_step2003.pt', partial)
    partial_rejection = reject(lambda: learning.load_final_checkpoint(OUTPUT / 'actual_step2003.pt', ctx, 'narrow'),
                               'A real step2003 checkpoint must not pass a step4000 final verifier')
    relabel_rejection = reject(lambda: learning.checkpoint_record(ctx, prediction_after, 4000),
                               'Three actual updates cannot be relabeled as2000')
    frozen_schedule_original = (OUTPUT / 'results/schedule.json').read_bytes()
    (OUTPUT / 'results/schedule.json').write_bytes(frozen_schedule_original + b' ')
    schedule_rejection = reject(lambda: run_iterations(ctx, 1), 'Schedule mutation must stop before another optimizer update')
    assert ctx.completed_updates == 3
    (OUTPUT / 'results/schedule.json').write_bytes(frozen_schedule_original)
    # Independent original loop, same actual input, same real initial moments.
    baseline = reference.model.build_model().to(device)
    baseline.load_state_dict(source['model_state'])
    baseline_optimizer = reference.train.optimizer_for(baseline)
    baseline_optimizer.load_state_dict(copy.deepcopy(source['optimizer_state']))
    for _ in range(3):
        reference.train.update(baseline, baseline_optimizer, old_images, old_targets)
    update_equivalence = {
        'model': reference.train.compare_tree(baseline.state_dict(), model.state_dict(), atol=0.0, rtol=0.0),
        'adam': reference.train.compare_tree(baseline_optimizer.state_dict(), optimizer.state_dict(), atol=0.0, rtol=0.0)}
    assert learning.state_digest({'model': source['model_state'], 'adam': source['optimizer_state']}) == source_state_before
    assert learning.sha(source_path) == learning.SOURCE_SHA256

    # Scheduling fixtures contain IDs only; they are never used as learning data.
    selection = learning.read_json(ROOT / 'selection.json')
    fixture = []
    for case in learning.TRAIN_CASES:
        for frame in selection['cases'][case]['source_frames']:
            for camera in learning.CAMERAS:
                fixture.append({'sample_id': f'fixture:{case}:{frame}:{camera}',
                    'world_state_id': f'fixture:{case}:{frame}', 'case_id': case,
                    'source_frame': frame, 'camera_id': camera, 'role': 'training',
                    'narrow_fit': frame in learning.FIT_FRAMES[case]})
    structured = SimpleNamespace(rows=fixture)
    generated = learning.make_schedule(structured, '0' * 64)
    assert generated == learning.make_schedule(structured, '0' * 64)
    schedule_indices = {}
    for branch in learning.BRANCHES:
        selected = learning.ordered_rows(structured, role='training', narrow=branch == 'narrow')
        schedule_indices[branch] = learning.batch_indices(generated, branch, [r['sample_id'] for r in selected])
    reserved = {'sample_id': 'fixture:reserved:cannot_reach_schedule', 'role': 'reserved'}
    assert generated == learning.make_schedule(SimpleNamespace(rows=fixture + [reserved]), '0' * 64)
    assert all(len(batch) == 20 for batches in schedule_indices.values() for batch in batches)
    for batch in generated['broad']['batch_world_state_ids']:
        assert sum(':synchronous:' in state for state in batch) == 2
        assert sum(':cross_phase:' in state for state in batch) == 2
    # A manual3-4-5 distance, a9-12-15 distance and exactly8px check grouping and >8.
    metric_prediction = labels.copy()
    hand = original['experiment']['joint_names'].index('left_wrist')
    metric_prediction[0, hand] += [3.0, 4.0]
    metric_prediction[1, 5] += [9.0, 12.0]
    metric_prediction[2, 3] += [8.0, 0.0]
    measurement = learning.measurements(rows, metric_prediction, original['experiment']['joint_names'])
    assert abs(measurement['groups']['all']['mean_error_px'] - 28.0 / 640) < 1e-12
    assert measurement['groups']['all']['max_error_px'] == 15.0
    assert measurement['groups']['all']['above_8px_count'] == 1
    assert abs(measurement['groups']['hands']['mean_error_px'] - 5.0 / 120) < 1e-12
    assert measurement['per_image'][0]['worst_joint'] == 'left_wrist'
    assert measurement['per_image'][1]['above_8px_count'] == 1
    assert measurement['per_image'][2]['above_8px_count'] == 0
    short = {'schema': 'dancemotion.step72.dataset.v1', 'width':1280, 'height':720,
             'input_width':640, 'input_height':360, 'joint_names':original['experiment']['joint_names'],
             'skeleton_edges':original['experiment']['skeleton_edges'], 'rows':[]}
    learning.write_json(OUTPUT / 'dataset.json', short)
    # The incomplete-row rejection still uses the actual immutable selection.
    (OUTPUT / 'experiment.json').write_bytes((ROOT / 'experiment.json').read_bytes())
    (OUTPUT / 'selection.json').write_bytes((ROOT / 'selection.json').read_bytes())
    dataset_rejection = reject(lambda: learning.validate_dataset(OUTPUT, reference),
                               'Incomplete capture rows must not become a training dataset')
    report = {'schema': 'dancemotion.step72.cpu_component_checks.v1',
              'status': 'REAL_CPU_COMPONENT_CHECKS_PASSED', 'production_run_performed': False,
              'actual_optimizer_updates_in_step72_loop': 3, 'actual_final_step':2003,
              'independent_original_reference_control_updates':3,
              'images': 'Exact original twenty Step69 images and labels, not new Step72 captures',
              'runtime':runtime, 'source_checkpoint_sha256':learning.SOURCE_SHA256,
              'source_checkpoint_and_in_memory_source_unchanged':True,
              'source_prediction_maximum_coordinate_difference_px':source_gap,
              'new_and_original_decoder_and_normalizer_exact_equal':True,
              'first_update_checks':first_update, 'three_update_equivalence_to_original_loop':update_equivalence,
              'actual_partial_checkpoint':receipt,
              'partial_checkpoint_rejection':partial_rejection, 'step_relabel_rejection':relabel_rejection,
              'schedule_mutation_rejection':schedule_rejection,
              'incomplete_dataset_rejection':dataset_rejection,
              'schedule_structure_checks':{'updates':2000,'images_per_update':20,
                  'narrow_exposures_per_state':2000,'broad_exposures_per_state':125,
                  'two_states_per_case_per_broad_batch':True,'all_five_cameras_per_state':True,
                  'deterministic_seed72_schedule':True,'reserved_identifiers_excluded':True,
                  'scope':'Identifier-only fixtures; no synthetic learning outcomes'},
              'manual_metric_arithmetic_checked':True,
              'actual_step2003_training_metrics':learning.measurements(rows,learning.native_xy(prediction_after),
                  original['experiment']['joint_names']),
              'gpu_execution_tested':False, 'full_step72_dataset_tested':False,
              'test_script_sha256':learning.sha(Path(__file__)),
              'implementation_sha256':learning.implementation_bindings(ROOT)}
    learning.write_json(OUTPUT / 'checks.json', report)
    print(json.dumps({'status':report['status'],'actual_step':2003,'report':str(OUTPUT/'checks.json')},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    main(args.root, args.output)
