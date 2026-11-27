"""Independently score returned Step70 coordinates; execute no returned code."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import collections
import hashlib
import json
import math
import sys

import numpy as np


def strict(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def bad(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)
    def finite(value):
        if isinstance(value, float):
            assert math.isfinite(value)
        elif isinstance(value, dict):
            for child in value.values(): finite(child)
        elif isinstance(value, list):
            for child in value: finite(child)
    finite(result)
    return result


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def stats(distance, above=False):
    distance = np.asarray(distance, dtype=np.float64)
    assert distance.size and np.isfinite(distance).all()
    result = {'joint_observations': int(distance.size),
              'mean_error_px': float(distance.mean()),
              'median_error_px': float(np.median(distance)),
              'p95_error_px': float(np.quantile(distance, .95, method='linear')),
              'max_error_px': float(distance.max()),
              'mean_squared_euclidean_error_px2': float(np.mean(distance * distance))}
    if above:
        result['above_8px_count'] = int(np.count_nonzero(distance > 8.0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source_hashes, comparisons = {}, []
    def same(expected, actual, label):
        assert expected == actual, label
        comparisons.append({'check': label, 'exact': True})
    with ZipFile(args.archive) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        def read(name):
            raw = archive.read('step70/' + name)
            source_hashes[name] = digest(raw)
            return strict(raw)
        target_doc = read('reference/input/targets.json')
        experiment = read('experiment.json')
        verify = read('results/verification.json')
        source_verify = read('reference/results/verification.json')
        same(experiment['fit_criteria'], {'mean_error_px_at_most': 2.0, 'max_error_px_at_most': 8.0}, 'Frozen mean/max criteria')
        rows, joint_names = target_doc['rows'], target_doc['joint_names']
        ids = [row['sample_id'] for row in rows]
        assert len(ids) == len(set(ids)) == 20 and len(joint_names) == len(set(joint_names)) == 32
        truth = np.asarray([row['pixel_xy'] for row in rows], dtype=np.float64)
        assert truth.shape == (20, 32, 2) and np.isfinite(truth).all()
        cameras = sorted({row['camera_id'] for row in rows})
        cases = sorted({row['case'] for row in rows})
        moving = np.asarray([row['camera_id'] == 'camera_sweep_001' for row in rows], dtype=bool)
        hands = [joint_names.index(name) for name in ('left_wrist', 'left_palm', 'left_fingertip', 'right_wrist', 'right_palm', 'right_fingertip')]
        arm_names = [side + '_' + joint for side in ('left', 'right') for joint in ('shoulder', 'elbow', 'wrist', 'palm', 'fingertip')]
        arms = [joint_names.index(name) for name in arm_names]
        nonarms = [i for i in range(32) if i not in arms]
        predictions, errors, summary = {}, {}, {}
        for branch, path in [('baseline', 'reference/results/predictions.json'), ('control', 'results/control/predictions.json'), ('lower_lr', 'results/lower_lr/predictions.json')]:
            doc = read(path)
            same([row['sample_id'] for row in doc['rows']], ids, branch + ' sample associations')
            same(doc['normalization_width_px'], 1280, branch + ' native coordinate width')
            same(doc['step'], 2000 if branch == 'baseline' else 4000, branch + ' declared final update')
            prediction = np.asarray([row['pixel_xy'] for row in doc['rows']], dtype=np.float64)
            assert prediction.shape == truth.shape and np.isfinite(prediction).all()
            error = np.linalg.norm(prediction - truth, axis=-1)
            predictions[branch], errors[branch] = prediction, error
            fit = stats(error)
            fit['per_image'] = [dict(stats(error[i]), **{key: row[key] for key in ('sample_id', 'case', 'source_frame', 'camera_id')}) for i, row in enumerate(rows)]
            fit['per_joint'] = [dict(stats(error[:, i]), joint_name=name) for i, name in enumerate(joint_names)]
            fit['per_case'] = {case: stats(error[[i for i, row in enumerate(rows) if row['case'] == case]]) for case in cases}
            fit['per_camera'] = {camera: stats(error[[i for i, row in enumerate(rows) if row['camera_id'] == camera]]) for camera in cameras}
            groups = {'fixed': stats(error[~moving], True), 'moving': stats(error[moving], True), 'distal_hands': stats(error[:, hands], True)}
            response, extra_response = {}, {}
            for camera in cameras:
                ix = [i for i, row in enumerate(rows) if row['camera_id'] == camera]
                a = truth[ix] - truth[ix].mean(axis=0, keepdims=True)
                b = prediction[ix] - prediction[ix].mean(axis=0, keepdims=True)
                energy_a, energy_b = float(np.sum(a * a)), float(np.sum(b * b))
                response[camera] = {'sample_count': len(ix),
                    'response_gain': float(np.sum(a * b)) / energy_a if energy_a else None,
                    'target_centered_energy_px2': energy_a,
                    'predicted_centered_energy_px2': energy_b,
                    'centered_residual_sse_px2': float(np.sum((b - a) ** 2)),
                    'target_variation_rms_px': float(np.sqrt(np.mean(np.sum(a * a, axis=-1)))),
                    'predicted_variation_rms_px': float(np.sqrt(np.mean(np.sum(b * b, axis=-1))))}
                bias = (prediction[ix] - truth[ix]).mean(axis=0, keepdims=True)
                extra_response[camera] = {'camera_common_bias_sse_px2': float(len(ix) * np.sum(bias * bias)),
                    'within_camera_variation_residual_sse_px2': float(np.sum((b - a) ** 2)),
                    'constant_per_camera_target_mean_error': stats(np.linalg.norm(truth[ix].mean(axis=0, keepdims=True) - truth[ix], axis=-1))}
            goal = bool(fit['mean_error_px'] <= 2.0 and fit['max_error_px'] <= 8.0)
            observed = verify['baseline'] if branch == 'baseline' else verify['branches'][branch]
            same(fit, observed['fit_metrics'], branch + ' full global/per-image/per-joint/per-case/per-camera metrics')
            same(groups, observed['grouped_metrics'], branch + ' fixed/moving/hand metrics')
            same(response, observed['within_camera_response'], branch + ' per-camera centered response metrics')
            same(goal, observed['fit_goal_met'], branch + ' frozen fit outcome')
            same(int(np.count_nonzero(error > 8)), observed['above_8px_count'], branch + ' count above8')
            if branch == 'baseline':
                same(fit, source_verify['fit_metrics'], 'Unchanged original Step69 metrics')
                same(goal, source_verify['fit_goal_met'], 'Unchanged original Step69 failure')
            else:
                worker_report = read('results/' + branch + '/report.json')
                for key, value in [('fit_metrics', fit), ('grouped_metrics', groups), ('within_camera_response', response), ('fit_goal_met', goal), ('above_8px_count', int(np.count_nonzero(error > 8)))]:
                    same(value, worker_report[key], branch + ' worker report ' + key)
                same(observed['fresh_checkpoint_fit_goal_met'], goal, branch + ' declared fresh checkpoint fit outcome')
                if observed['maximum_saved_prediction_difference_px'] == 0.0:
                    same(fit, observed['fresh_checkpoint_fit_metrics'], branch + ' fresh metrics consistent with declared zero prediction difference')
            flat_order = np.argsort(error.ravel())[::-1]
            worst = []
            for flat in flat_order[:20]:
                i, j = np.unravel_index(flat, error.shape)
                worst.append({'sample_id': ids[i], 'case': rows[i]['case'], 'frame': rows[i]['source_frame'], 'camera': rows[i]['camera_id'],
                              'joint': joint_names[j], 'error_px': float(error[i, j]), 'target_xy': truth[i, j].tolist(), 'predicted_xy': prediction[i, j].tolist()})
            count_by_joint = {joint_names[j]: int(np.count_nonzero(error[:, j] > 8)) for j in range(32) if np.any(error[:, j] > 8)}
            summary[branch] = {'fit_metrics': fit, 'fit_goal_met': goal, 'above_8px_count': int(np.count_nonzero(error > 8)),
                              'images_with_points_above_8px': int(np.count_nonzero(np.any(error > 8, axis=1))),
                              'above_8px_by_joint': count_by_joint,
                              'grouped_metrics': groups, 'within_camera_response': response,
                              'response_decomposition': extra_response,
                              'arm_sse_fraction': float(np.sum(error[:, arms] ** 2) / np.sum(error ** 2)),
                              'nonarm_metrics': stats(error[:, nonarms], True), 'worst_20': worst}
        changes = {}
        for branch in ('control', 'lower_lr'):
            delta = errors[branch] - errors['baseline']
            base_mean = summary['baseline']['fit_metrics']['mean_error_px']
            base_max = summary['baseline']['fit_metrics']['max_error_px']
            groups = {'all': np.ones((20, 32), dtype=bool), 'fixed': np.broadcast_to((~moving)[:, None], (20, 32)),
                      'moving': np.broadcast_to(moving[:, None], (20, 32)),
                      'hands': np.broadcast_to(np.isin(np.arange(32), hands)[None, :], (20, 32))}
            changes[branch] = {'mean_error_reduction_percent': 100 * (1 - summary[branch]['fit_metrics']['mean_error_px'] / base_mean),
                              'maximum_error_reduction_percent': 100 * (1 - summary[branch]['fit_metrics']['max_error_px'] / base_max),
                              'joint_changes': {group: {'improved': int(np.count_nonzero(delta[mask] < 0)), 'worsened': int(np.count_nonzero(delta[mask] > 0)),
                                                        'equal': int(np.count_nonzero(delta[mask] == 0)), 'median_error_change_px': float(np.median(delta[mask]))} for group, mask in groups.items()},
                              'per_image': [{'sample_id': ids[i], 'case': row['case'], 'frame': row['source_frame'], 'camera': row['camera_id'],
                                             'mean_error_delta_px': float(delta[i].mean()), 'maximum_error_delta_px': float(errors[branch][i].max() - errors['baseline'][i].max()),
                                             'joints_improved': int(np.count_nonzero(delta[i] < 0)), 'joints_worsened': int(np.count_nonzero(delta[i] > 0))} for i, row in enumerate(rows)]}
        paired_motion = []
        for case in cases:
            for camera in cameras:
                ix = sorted([i for i, row in enumerate(rows) if row['case'] == case and row['camera_id'] == camera], key=lambda i: rows[i]['source_frame'])
                assert len(ix) == 2
                i0, i1 = ix
                for name in ('left_palm', 'right_palm'):
                    j = joint_names.index(name)
                    tdelta = truth[i1, j] - truth[i0, j]
                    record = {'case': case, 'camera': camera, 'joint': name, 'frames': [rows[i]['source_frame'] for i in ix],
                              'target_delta_xy': tdelta.tolist(), 'target_displacement_px': float(np.linalg.norm(tdelta)), 'predictions': {}}
                    for branch in predictions:
                        pdelta = predictions[branch][i1, j] - predictions[branch][i0, j]
                        record['predictions'][branch] = {'delta_xy': pdelta.tolist(), 'displacement_px': float(np.linalg.norm(pdelta)),
                                                         'vector_delta_error_px': float(np.linalg.norm(pdelta - tdelta))}
                    paired_motion.append(record)
        curves = {}
        for branch in ('control', 'lower_lr'):
            name = 'results/' + branch + '/curve.jsonl'; raw = archive.read('step70/' + name); source_hashes[name] = digest(raw)
            curve = [strict(line) for line in raw.decode('utf-8').splitlines()]
            same([row['step'] for row in curve], [2000, 2001, *range(2100, 4001, 100)], branch + ' sampled progress updates')
            for key in ('mean_error_px', 'max_error_px'):
                same(curve[-1][key], summary[branch]['fit_metrics'][key], branch + ' final curve ' + key)
            same(curve[-1]['above_8px_count'], summary[branch]['above_8px_count'], branch + ' final curve count above8')
            curves[branch] = {'sampled_steps': len(curve), 'sampled_steps_meeting_frozen_goal': [row['step'] for row in curve if row['mean_error_px'] <= 2 and row['max_error_px'] <= 8],
                             'sampled_steps_mean_above_2px': [row['step'] for row in curve if row['mean_error_px'] > 2],
                             'curve': [{key: row[key] for key in ('step', 'mean_error_px', 'max_error_px', 'above_8px_count')} for row in curve],
                             'final_update_remains_declared_outcome': True}
    points = []
    for i, row in enumerate(rows):
        for j, name in enumerate(joint_names):
            points.append({'sample_id': ids[i], 'case': row['case'], 'frame': row['source_frame'], 'camera': row['camera_id'], 'joint': name,
                           'target_xy': truth[i, j].tolist(),
                           'predictions': {branch: {'xy': prediction[i, j].tolist(), 'error_xy': (prediction[i, j] - truth[i, j]).tolist(),
                                                    'error_px': float(errors[branch][i, j]), 'above_8px': bool(errors[branch][i, j] > 8)} for branch, prediction in predictions.items()}})
    result = {'schema': 'dancemotion.step70.independent_return_coordinate_analysis.v1', 'status': 'STEP70_RETURN_COORDINATE_METRICS_EXACTLY_REPRODUCED',
              'source_archive': str(args.archive.resolve()), 'archive_bytes': args.archive.stat().st_size,
              'archive_sha256': digest(args.archive.read_bytes()), 'read_source_files_sha256': source_hashes,
              'sample_count': 20, 'joint_count': 32, 'joint_observations_per_condition': 640,
              'all_predictions_measured': 1920, 'case_count': len(cases), 'camera_count': len(cameras),
              'world_sample_count': len({row['world_sample_id'] for row in rows}),
              'original_images_used_for_all_fits': True, 'independent_generalization_evaluated': False,
              'original_step69_fit_goal_met': False, 'fit_criteria': experiment['fit_criteria'],
              'conditions': summary, 'changes_from_original': changes, 'paired_palm_motion': paired_motion,
              'sampled_curves': curves, 'exact_comparisons': comparisons, 'exact_comparison_count': len(comparisons),
              'interpretation': ['Both continuations improved mean and worst errors relative to Step69, but neither meets the frozen maximum8px target.',
                                 'The unchanged-rate control improves more than the lower-rate continuation in this paired fixed-budget experiment.',
                                 'Control has a strong moving-view fit and a clear increase in fixed-camera response, largest for room_SW; room_SE remains close to constant-pose behavior.',
                                 'The control median error increased and many previously small joint errors worsened, so improvement is not uniform.',
                                 'All remaining >8px control observations are in fixed-camera synchronous views and distal hand joints.',
                                 'Camera-centered response is descriptive fit-set variation; moving-camera response includes changes in view and does not isolate pose understanding.',
                                 'No learning rate is established as globally optimal, and no checkpoint or budget was selected after inspecting this audit.'],
              'not_performed': ['model inference', 'optimizer updates', 'execution of returned code', 'independent held-out evaluation', 'full archive inventory audit', 'image pixel rendering'],
              'python': sys.version, 'numpy': np.__version__, 'script_sha256': digest(Path(__file__).read_bytes())}
    for name, value in [('metrics_audit.json', result), ('point_residuals.json', {'schema': 'dancemotion.step70.return_point_residuals.v1', 'rows': points})]:
        with (args.output / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'comparisons': len(comparisons),
                      'conditions': {name: {key: d['fit_metrics'][key] for key in ('mean_error_px', 'max_error_px', 'median_error_px')} | {'above8': d['above_8px_count'], 'goal': d['fit_goal_met']} for name, d in summary.items()},
                      'changes': {name: data['joint_changes'] for name, data in changes.items()}}, indent=2))


if __name__ == '__main__':
    main()
