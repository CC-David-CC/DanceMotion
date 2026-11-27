"""Analyze the genuine Step69 returned predictions, without importing Torch.

All errors are native 1280x720 continuous-edge pixel errors. This independent
readback does not execute or claim to reproduce the neural network itself.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'step69_return_reconstructed'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def scalar_summary(distance):
    a = np.asarray(distance, dtype=np.float64)
    return {'count': int(a.size), 'mean_error_px': float(a.mean()),
            'median_error_px': float(np.median(a)), 'p95_error_px': float(np.quantile(a, .95)),
            'max_error_px': float(a.max()),
            'mean_squared_euclidean_error_px2': float(np.mean(a * a)),
            'rmse_euclidean_px': float(np.sqrt(np.mean(a * a))),
            'count_above_2px': int(np.count_nonzero(a > 2)),
            'count_above_5px': int(np.count_nonzero(a > 5)),
            'count_above_8px': int(np.count_nonzero(a > 8)),
            'count_above_10px': int(np.count_nonzero(a > 10))}


def difference_summary(error):
    e = np.asarray(error, dtype=np.float64)
    d = np.linalg.norm(e, axis=-1)
    flattened = e.reshape(-1, 2)
    return {**scalar_summary(d),
            'mean_signed_error_xy_px': flattened.mean(axis=0).tolist(),
            'coordinate_mae_xy_px': np.abs(flattened).mean(axis=0).tolist(),
            'coordinate_rmse_xy_px': np.sqrt(np.mean(flattened * flattened, axis=0)).tolist()}


def read_predictions(name, ids, expected_step):
    obj = load(ROOT / 'results' / name)
    assert obj['schema'] == 'dancemotion.step69.predictions.v1'
    assert obj['step'] == expected_step and obj['normalization_width_px'] == 1280
    assert [row['sample_id'] for row in obj['rows']] == ids
    data = np.asarray([row['pixel_xy'] for row in obj['rows']], dtype=np.float64)
    assert data.shape == (20, 32, 2) and np.isfinite(data).all()
    return data


def response_summary(truth_change, predicted_change):
    true, pred = np.asarray(truth_change), np.asarray(predicted_change)
    ts, ps = float(np.sum(true * true)), float(np.sum(pred * pred))
    dot = float(np.sum(true * pred))
    return {
        'truth_change_vector_norm': math.sqrt(ts),
        'prediction_change_vector_norm': math.sqrt(ps),
        'truth_change_mean_joint_distance_px': float(np.linalg.norm(true, axis=-1).mean()),
        'prediction_change_mean_joint_distance_px': float(np.linalg.norm(pred, axis=-1).mean()),
        'change_error_mean_joint_distance_px': float(np.linalg.norm(pred - true, axis=-1).mean()),
        'change_error_max_joint_distance_px': float(np.linalg.norm(pred - true, axis=-1).max()),
        'least_squares_response_gain': dot / ts if ts > 1e-20 else None,
        'response_norm_ratio': math.sqrt(ps / ts) if ts > 1e-20 else None,
        'response_cosine': dot / math.sqrt(ts * ps) if ts * ps > 1e-20 else None,
    }


def main():
    exp = load(ROOT / 'input/experiment.json')
    targets = load(ROOT / 'input/targets.json')
    sensors = load(ROOT / 'input/sensors.json')
    rows, names = targets['rows'], targets['joint_names']
    ids = [r['sample_id'] for r in rows]
    assert len(ids) == len(set(ids)) == 20
    assert ids == [r['sample_id'] for r in sensors]
    assert names == exp['joint_names'] and len(names) == 32
    true = np.asarray([r['pixel_xy'] for r in rows], dtype=np.float64)
    assert true.shape == (20, 32, 2) and np.isfinite(true).all()
    prediction = read_predictions('predictions.json', ids, 2000)
    midpoint = read_predictions('midpoint_predictions.json', ids, 1000)
    reference = read_predictions('reference_next_predictions.json', ids, 1001)
    initial = read_predictions('initial_predictions.json', ids, 0)
    err = prediction - true
    distance = np.linalg.norm(err, axis=2)
    summary = difference_summary(err)
    published = load(ROOT / 'results/verification.json')
    for key in ('mean_error_px', 'median_error_px', 'p95_error_px', 'max_error_px',
                'mean_squared_euclidean_error_px2'):
        assert abs(summary[key] - published['fit_metrics'][key]) < 1e-12
    assert published['fit_goal_met'] is False
    assert summary['mean_error_px'] <= 2 and summary['max_error_px'] > 8
    camera_ids = exp['camera_order']
    global_mean = np.broadcast_to(true.mean(axis=0, keepdims=True), true.shape)
    camera_mean = np.empty_like(true)
    camera_results, common_bias_sse, centered_error_sse = {}, 0., 0.
    for camera in camera_ids:
        indices = [i for i, row in enumerate(rows) if row['camera_id'] == camera]
        t, p = true[indices], prediction[indices]
        camera_mean[indices] = t.mean(axis=0, keepdims=True)
        tc, pc = t - t.mean(axis=0, keepdims=True), p - p.mean(axis=0, keepdims=True)
        mean_error = (p - t).mean(axis=0, keepdims=True)
        common = float(len(indices) * np.sum(mean_error * mean_error))
        variable = float(np.sum(((p - t) - mean_error)**2))
        common_bias_sse += common; centered_error_sse += variable
        camera_results[camera] = {
            'final_fit': difference_summary(p - t),
            'camera_mean_reference': difference_summary(camera_mean[indices] - t),
            'centered_pose_response': response_summary(tc, pc),
            'camera_common_joint_bias_sse_px2': common,
            'missed_within_camera_pose_contrast_sse_px2': variable,
            'per_joint_mean_bias_xy_px': {name: mean_error[0, j].tolist() for j, name in enumerate(names)},
        }
    total_sse = float(np.sum(err * err))
    assert abs(common_bias_sse + centered_error_sse - total_sse) < 1e-9
    baseline_global = difference_summary(global_mean - true)
    baseline_camera = difference_summary(camera_mean - true)
    assert abs(baseline_global['mean_error_px'] - published['baselines']['global_fit_mean_pose']['mean_error_px']) < 1e-12
    assert abs(baseline_camera['mean_error_px'] - published['baselines']['supervision_only_per_camera_mean_pose']['mean_error_px']) < 1e-12
    image_rows = []
    for i, row in enumerate(rows):
        worst = int(np.argmax(distance[i]))
        image_rows.append({'sample_id': row['sample_id'], 'case': row['case'], 'source_frame': row['source_frame'],
                           'camera_id': row['camera_id'], 'image_path': sensors[i]['image_path'],
                           'original_image_path': row['original_image_path'],
                           'worst_joint': names[worst], **difference_summary(err[i])})
    joint_rows = []
    for j, name in enumerate(names):
        joint_rows.append({'joint': name, **difference_summary(err[:, j]),
                           'squared_error_share': float(np.sum(err[:, j]**2) / total_sse)})
    region_indices = {'trunk_head': list(range(6)), 'left_arm': list(range(6, 11)),
                      'right_arm': list(range(11, 16)), 'left_leg_foot': list(range(16, 24)),
                      'right_leg_foot': list(range(24, 32))}
    regions = {region: {'joints': [names[j] for j in js], **difference_summary(err[:, js]),
                        'squared_error_share': float(np.sum(err[:, js]**2) / total_sse)}
               for region, js in region_indices.items()}
    cases = {case: difference_summary(err[[i for i, row in enumerate(rows) if row['case'] == case]])
             for case in sorted({r['case'] for r in rows})}
    pair_results = []
    for case in ('synchronous', 'cross_phase'):
        frames = exp['selection'][case]
        for camera in camera_ids:
            a, b = [next(i for i, row in enumerate(rows) if (row['case'], row['source_frame'], row['camera_id'])
                         == (case, frame, camera)) for frame in frames]
            dt, dp = true[b] - true[a], prediction[b] - prediction[a]
            result = {'case': case, 'camera_id': camera, 'from_frame': frames[0], 'to_frame': frames[1],
                      **response_summary(dt, dp), 'joint_changes': []}
            for j, name in enumerate(names):
                result['joint_changes'].append({'joint': name, 'truth_delta_xy_px': dt[j].tolist(),
                                                'prediction_delta_xy_px': dp[j].tolist(),
                                                'truth_delta_length_px': float(np.linalg.norm(dt[j])),
                                                'prediction_delta_length_px': float(np.linalg.norm(dp[j])),
                                                'delta_error_px': float(np.linalg.norm(dp[j] - dt[j]))})
            result['joint_changes'].sort(key=lambda x: x['delta_error_px'], reverse=True)
            pair_results.append(result)
    point_rows = []
    for i, row in enumerate(rows):
        for j, name in enumerate(names):
            point_rows.append({'sample_id': row['sample_id'], 'case': row['case'], 'source_frame': row['source_frame'],
                               'camera_id': row['camera_id'], 'joint': name,
                               'target_xy_px': true[i, j].tolist(), 'prediction_xy_px': prediction[i, j].tolist(),
                               'error_vector_xy_px': err[i, j].tolist(), 'error_px': float(distance[i, j]),
                               'camera_mean_xy_px': camera_mean[i, j].tolist(),
                               'prediction_distance_from_camera_mean_px': float(np.linalg.norm(prediction[i, j] - camera_mean[i, j])),
                               'camera_mean_error_px': float(np.linalg.norm(camera_mean[i, j] - true[i, j])),
                               'midpoint_error_px': float(np.linalg.norm(midpoint[i, j] - true[i, j]))})
    point_rows.sort(key=lambda x: x['error_px'], reverse=True)
    # Removing a per-camera average residual is a descriptive decomposition, not
    # a corrected prediction or a new accepted model. No source is modified.
    signed = err.reshape(-1, 2)
    all_global_offset = signed.mean(axis=0)
    global_bias_share = float(len(signed) * np.sum(all_global_offset**2) / total_sse)
    first_curve = [json.loads(line) for line in (ROOT/'results/curve_first.jsonl').read_text().splitlines()]
    resume_curve = [json.loads(line) for line in (ROOT/'results/curve_resume.jsonl').read_text().splitlines()]
    curve_by_step = {r['step']: r for r in first_curve}
    duplicate1000 = curve_by_step[1000]
    for field in ('mean_pixel_error', 'median_pixel_error', 'p95_pixel_error', 'max_pixel_error'):
        assert duplicate1000[field] == resume_curve[0][field]
    curve_by_step.update({r['step']: r for r in resume_curve})
    spikes = []
    for step in (1200, 1600):
        before, at, after = [curve_by_step[x] for x in (step - 100, step, step + 100)]
        spikes.append({'step': step, 'before': before, 'at': at, 'after': after,
                       'gradient_norm_ratio_to_previous_sample': at['gradient_l2_norm'] / before['gradient_l2_norm'],
                       'mean_error_ratio_to_previous_sample': at['mean_pixel_error'] / before['mean_pixel_error'],
                       'median_error_ratio_to_previous_sample': at['median_pixel_error'] / before['median_pixel_error'],
                       'max_error_ratio_to_previous_sample': at['max_pixel_error'] / before['max_pixel_error'],
                       'scope': 'Only these sampled curve rows are available; no per-joint predictions at this update.'})
    midpoint_dist = np.linalg.norm(midpoint - true, axis=2)
    reference_dist = np.linalg.norm(reference - true, axis=2)
    final_half = {'midpoint': scalar_summary(midpoint_dist), 'final': scalar_summary(distance),
                  'joint_observations_improved': int(np.count_nonzero(distance < midpoint_dist)),
                  'joint_observations_worsened': int(np.count_nonzero(distance > midpoint_dist)),
                  'joint_observations_equal': int(np.count_nonzero(distance == midpoint_dist)),
                  'mean_improvement_px': float(np.mean(midpoint_dist - distance)),
                  'model_prediction_change_mean_px': float(np.linalg.norm(prediction - midpoint, axis=2).mean())}
    gradients = [r for r in curve_by_step.values() if r['step'] >= 500 and 'gradient_l2_norm' in r]
    corr = float(np.corrcoef([math.log10(r['gradient_l2_norm']) for r in gradients],
                             [r['mean_pixel_error'] for r in gradients])[0, 1])
    reductions = {'global_mean_pose_euclidean_mean_reduction_fraction': 1 - summary['mean_error_px']/baseline_global['mean_error_px'],
                  'camera_mean_pose_euclidean_mean_reduction_fraction': 1 - summary['mean_error_px']/baseline_camera['mean_error_px'],
                  'camera_mean_pose_squared_error_reduction_fraction': 1 - summary['mean_squared_euclidean_error_px2']/baseline_camera['mean_squared_euclidean_error_px2']}
    view_families = {}
    for family, indices in (
        ('fixed_views', [i for i, row in enumerate(rows) if row['camera_id'] != 'camera_sweep_001']),
        ('moving_view', [i for i, row in enumerate(rows) if row['camera_id'] == 'camera_sweep_001']),
    ):
        view_families[family] = {'image_count': len(indices),
                                 'final_fit': difference_summary(err[indices]),
                                 'camera_mean_reference': difference_summary(camera_mean[indices] - true[indices])}
    image_rows.sort(key=lambda x: x['max_error_px'], reverse=True)
    joint_rows.sort(key=lambda x: x['mean_error_px'], reverse=True)
    report = {
        'schema': 'dancemotion.step69.return_residual_analysis.v1',
        'status': 'ACTUAL_RETURNED_PREDICTION_METRICS_RECOMPUTED',
        'torch_imported_or_model_executed': False,
        'source_root': str(ROOT.resolve()), 'analysis_script_sha256': digest(Path(__file__)),
        'input_sha256': {r: digest(ROOT/r) for r in ('input/experiment.json', 'input/targets.json', 'input/sensors.json',
                                                   'results/predictions.json', 'results/midpoint_predictions.json',
                                                   'results/reference_next_predictions.json', 'results/curve_first.jsonl',
                                                   'results/curve_resume.jsonl', 'results/verification.json')},
        'all_sample_associations_match': True,
        'counts': {'images': 20, 'joints_per_image': 32, 'joint_observations': 640,
                   'images_with_any_error_above_8px': sum(x['count_above_8px'] > 0 for x in image_rows),
                   'distinct_joints_with_any_error_above_8px': sum(x['count_above_8px'] > 0 for x in joint_rows)},
        'fit_metrics': summary, 'declared_fit_goal': exp['fit_criteria'],
        'mean_criterion_met': True, 'maximum_criterion_met': False,
        'source_dataset_status': exp['source_dataset_status'],
        'baselines': {'global_mean_pose': baseline_global, 'supervision_only_per_camera_mean_pose': baseline_camera},
        'relative_improvements': reductions,
        'residual_decomposition': {'total_squared_error_px2': total_sse,
                                   'global_translation_bias_squared_error_fraction': global_bias_share,
                                   'per_camera_per_joint_mean_bias_squared_error_px2': common_bias_sse,
                                   'per_camera_per_joint_mean_bias_squared_error_fraction': common_bias_sse/total_sse,
                                   'missed_within_camera_pose_contrast_squared_error_px2': centered_error_sse,
                                   'missed_within_camera_pose_contrast_squared_error_fraction': centered_error_sse/total_sse,
                                   'interpretation': 'Descriptive decomposition of actual residuals; no predictions are corrected.'},
        'per_case': cases, 'per_camera': camera_results, 'per_region': regions,
        'fixed_versus_moving_view_results': view_families,
        'per_image_worst_first': image_rows, 'per_joint_highest_mean_first': joint_rows,
        'points_above_8px': [r for r in point_rows if r['error_px'] > 8],
        'worst_twenty_joint_observations': point_rows[:20],
        'within_case_same_camera_motion_response': pair_results,
        'midpoint_to_final': final_half,
        'saved_update_1000_first_and_resume_metric_rows_equal': True,
        'reference_update_1001_metrics': scalar_summary(reference_dist),
        'initial_fit_metrics': difference_summary(initial - true),
        'curve_spikes': spikes,
        'sampled_curve_log_gradient_vs_mean_error_pearson_r_from_step500': corr,
        'curve_correlation_scope': 'Descriptive correlation over sampled updates of one trajectory; no causal attribution.',
        'observations': [
            'All above-8-pixel failures are wrists, palms or fingertips; no trunk, leg, foot, shoulder or elbow crosses that limit.',
            'The fixed-view predictions are nearly constant across the four poses in each camera and close to camera-conditional mean poses.',
            'The aggregate mean-error improvement over a camera-conditional mean comes from the four moving-view images; the sixteen fixed-view images have a slightly worse mean.',
            'The moving-view images also differ in camera position/background and apparent body size, so their stronger response does not isolate anatomical-pose recognition.',
            'The update-1000 prediction metrics are identical across the two processes. The later error spikes are not a discontinuity at the saved restart boundary.',
        ],
        'hypotheses_and_discriminating_checks': [
            {'hypothesis': 'A simple global coordinate offset explains the miss.',
             'evidence_against': 'Only 0.256% of residual squared error is explained by one global translation; source target/observation association and normalization were audited separately.',
             'scope': 'This is not a proof that every possible label defect is absent.'},
            {'hypothesis': 'Optimization or the current final readout leaves useful encoded image differences unused.',
             'evidence_for': 'Constant-learning-rate training shows sampled gradient/error spikes and weak improvement after update1000; fixed-camera predictions stay near conditional means.',
             'next_check': 'On CPU, inspect the saved 128-dimensional penultimate features and solve one final affine readout by declared SVD least squares on the same fit set. Evaluate the actual FP32 cloned network and report feature singular values, conditioning and coefficient norms.'},
            {'hypothesis': 'The learned representation suppresses small fixed-view pose changes.',
             'evidence_for': 'Fixed-camera centered pose response is very weak while moving-view response is strong. The five stride-2 convolutions have total spatial stride32.',
             'qualification': 'Striding alone does not prove information loss: feature channels may retain fine detail. Body size and camera/background variation are confounded.',
             'next_check': 'A stable final-affine refit can test whether the already learned features contain fit-set signal; a numerically unstable or rank-deficient solve is also a reportable result.'},
        ],
        'recommended_next_bounded_probe': {
            'name': 'Frozen-feature final-affine capacity and conditioning diagnostic',
            'compute': 'CPU suffices for one feature forward pass, an SVD solve, and cloned-network evaluation.',
            'fixed': ['Original twenty RGB images and targets', 'Original feature extractor and hidden layer weights',
                      'Original Step69 checkpoint preserved', 'Original2px mean/8px maximum criterion retained for comparison'],
            'measured': ['CPU-versus-saved-GPU prediction discrepancy', 'Post-resize tensor hashes and runtime versions',
                        'Penultimate feature singular spectrum/rank', 'Final-readout coefficient magnitude',
                        'FP64 algebraic residual versus actual FP32 network residual', 'Fixed-camera pose-contrast response'],
            'positive_interpretation': 'A stable FP32 fit means the current representation contains enough information to fit these examples and a readout/optimization limitation is sufficient to explain this miss.',
            'negative_interpretation': 'A deficient or ill-conditioned solve leaves representation/precision limitations in play. It does not by itself justify new data or a larger architecture.',
            'not_claimed': ['Retroactive Step69 success', 'Independent generalization', 'Human-pose semantics', 'Robustness to new images'],
        },
        'visual_spot_check': {'actual_images_viewed': ['input/images/001.png', 'input/images/006.png'],
                              'observation': 'The original synchronous room_NE pair visibly changes arm configuration. This was a qualitative raw-PNG inspection, not a joint-visibility classification or user approval.'},
        'limits': ['No neural-network execution or hidden feature inspection performed by this script.',
                   'All metrics are resubstitution on the exact fit images; no independent generalization claim.',
                   'Only midpoint/reference/final prediction tables were returned, so spike locations cannot be localized by joint.',
                   'Small-image detail, learned representation and optimization are competing hypotheses until controlled tests.'],
    }
    save(HERE/'residual_analysis.json', report)
    save(HERE/'point_residuals.json', {'schema':'dancemotion.step69.point_residuals.v1', 'rows':point_rows})
    print(json.dumps({'status':report['status'], 'metrics':summary, 'counts':report['counts'],
                      'decomposition':report['residual_decomposition'], 'regions':regions,
                      'worst_ten':point_rows[:10],
                      'images':[{k:x[k] for k in ('case','source_frame','camera_id','mean_error_px','max_error_px','count_above_8px','worst_joint')} for x in image_rows]}, indent=2))


if __name__ == '__main__':
    main()
