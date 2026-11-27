"""Bind the generated Step71 HTML to actual CPU records, then check its JS UI.

These checks use actual data and PNG references. DOM/canvas API stubs exercise
navigation and draw calls; they do not claim browser pixel rendering.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json
import re
import subprocess
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root, output = args.package.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    html = (root / 'index.html').read_text()
    original_html_sha = sha(root / 'index.html')
    script = re.search(r'<script>\n(.*?)\n</script>', html, re.S).group(1)
    raw = script.split('const D=', 1)[1].split(';\nconst q=', 1)[0]
    data = json.loads(raw)
    read = lambda name: json.loads((root / name).read_text())
    dataset, report, predictions = read('dataset.json'), read('report.json'), read('predictions.json')
    rows = dataset['rows']
    ids = [row['sample_id'] for row in rows]
    assert [row['sample_id'] for row in data['samples']] == ids
    assert data['names'] == dataset['joint_names'] and data['edges'] == dataset['skeleton_edges']
    assert data['counts'] == {'all': 60, 'fit': 20, 'unused': 40, 'unused_unique_rgb': 35}
    report_by_id = {}
    for model in data['model_order']:
        report_by_id[model] = {row['sample_id']: row for subset in ('fit', 'unused')
                               for row in report['models'][model]['subsets'][subset]['fit_metrics']['per_image']}
        for subset in data['subset_order']:
            actual = data['models'][model]['subsets'][subset]
            expected = report['models'][model]['subsets'][subset]
            assert actual['sample_count'] == expected['sample_count']
            assert actual['metrics'] == {k: v for k, v in expected['fit_metrics'].items()
                                         if k not in ('per_image', 'per_joint', 'per_case', 'per_camera')}
            assert actual['grouped_metrics'] == expected['grouped_metrics']
            assert actual['above_8px_count'] == expected['above_8px_count']
        assert data['models'][model]['native_fit_goal_met'] is False
    for i, row in enumerate(data['samples']):
        source = rows[i]
        assert row['truth'] == dataset['targets_xy'][i]
        assert row['image'] == source['image_path'] and sha(root / row['image']) == source['png_sha256']
        assert (row['case'], row['frame'], row['camera'], row['subset']) == (source['case'], source['source_frame'], source['camera_id'], source['subset'])
        for model in data['model_order']:
            assert row['predictions'][model] == predictions['models'][model]['rows'][i]['pixel_xy']
            assert row['metrics'][model] == report_by_id[model][row['sample_id']]
    generated = output / 'generated_review.js'
    generated.write_text(script)
    subprocess.run(['node', '--check', str(generated)], check=True, capture_output=True, text=True)
    renderer = Path(__file__).with_name('dm71_review.py')
    spec = importlib.util.spec_from_file_location('dm71_review_under_check', renderer)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    rejected = {}
    for name, changed_predictions, changed_report in (
        ('occupied_review', predictions, report),
        ('wrong_prediction_identity', copy.deepcopy(predictions), report),
        ('wrong_metric_identity', predictions, copy.deepcopy(report)),
    ):
        if name == 'wrong_prediction_identity':
            changed_predictions['models']['control']['rows'][0]['sample_id'] = 'not-the-observed-id'
        if name == 'wrong_metric_identity':
            changed_report['models']['control']['subsets']['unused']['fit_metrics']['per_image'][0]['sample_id'] = 'not-the-observed-id'
        try:
            module.write_review(root, dataset, changed_report, changed_predictions)
        except (ValueError, FileExistsError) as error:
            rejected[name] = {'exception': type(error).__name__, 'message': str(error)}
        else:
            raise AssertionError('Expected rejection: ' + name)
    assert rejected['occupied_review']['exception'] == 'FileExistsError'
    assert rejected['wrong_prediction_identity']['exception'] == 'ValueError'
    assert rejected['wrong_metric_identity']['exception'] == 'ValueError'
    assert sha(root / 'index.html') == original_html_sha
    subprocess.run(['node', str(Path(__file__).with_name('check_review_interactions.js')),
                    str(generated), str(output / 'interaction_receipt.json')], check=True, capture_output=True, text=True)
    result = {'schema': 'dancemotion.step71.offline_review_check.v1',
              'status': 'STEP71_ACTUAL_CPU_REVIEW_DATA_AND_INTERACTIONS_CHECKED',
              'actual_cpu_predictions_used': True, 'learning_results_invented': False,
              'displayed_observations': 60, 'fit_observations': 20, 'unused_observations': 40,
              'unique_unused_summary_observations': 35, 'all_observation_ids_matched': True,
              'target_coordinate_pairs_checked': 60 * 32, 'prediction_coordinate_pairs_checked': 60 * 32 * 3,
              'original_png_references_and_hashes_checked': 60,
              'per_image_and_subset_metrics_copied_exactly': True,
              'original_gpu_fit_outcomes_unchanged': True,
              'javascript_syntax_checked': True, 'rejections': rejected,
              'html_unchanged_by_checks': True, 'model_forwards_in_this_check': 0, 'optimizer_updates_in_this_check': 0,
              'browser_pixel_rendering_performed': False,
              'scope': 'Actual source/data/coordinate checks plus JavaScript DOM/canvas API stubs. The stubs test navigation and drawing arguments, not browser rasterization or visual quality.',
              'files_sha256': {'index.html': original_html_sha, 'dataset.json': sha(root / 'dataset.json'),
                               'report.json': sha(root / 'report.json'), 'predictions.json': sha(root / 'predictions.json'),
                               'dm71_review.py': sha(renderer), 'check_review.py': sha(__file__),
                               'check_review_interactions.js': sha(Path(__file__).with_name('check_review_interactions.js')),
                               'interaction_receipt.json': sha(output / 'interaction_receipt.json')}}
    with (output / 'receipt.json').open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'observations': 60, 'prediction_pairs': 5760, 'html_sha256': original_html_sha}))


if __name__ == '__main__':
    main()
