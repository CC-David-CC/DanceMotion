"""Exercise review structure using explicit analytic prediction fixtures.

This creates no model evidence and does not claim browser rendering or learning.
"""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from html.parser import HTMLParser

BASE = Path(__file__).resolve().parent
PACKAGE = BASE.parent / 'step69_package'
sys.path.insert(0, str(PACKAGE))
from dm69_data import decode, calculate_metrics, baselines
from dm69_review import write_review


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False))


class Inspector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.sources = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            self.ids.append(a['id'])
        if tag == 'script' and 'src' in a:
            self.sources.append(a['src'])


def main():
    work = Path(tempfile.mkdtemp(prefix='fixture-', dir=BASE))
    shutil.copytree(PACKAGE / 'input', work / 'input')
    result = work / 'results'; result.mkdir()
    data = decode(work / 'input')
    # This analytic fixture has 5 px error for every target; no learned model.
    xy = data['targets_xy'] + [3.0, 4.0]
    metrics = calculate_metrics(xy, data['targets_xy'], data['experiment']['joint_names'], data['rows'])
    assert metrics['mean_error_px'] == metrics['max_error_px'] == 5.0
    predicted = {'rows': [{'sample_id': r['sample_id'], 'pixel_xy': a.tolist()} for r, a in zip(data['rows'], xy)]}
    save(result / 'predictions.json', predicted)
    verification = {'status': 'STEP69_FINAL_CHECKPOINT_VERIFIED', 'fit_goal_met': False,
                    'fit_metrics': metrics, 'initial_fit_metrics': metrics, 'baselines': baselines(data),
                    'runtime': {'torch_version': 'EXPLICIT_TEST_FIXTURE_NO_TORCH', 'device': 'fixture',
                                'python_executable': 'NO_NATIVE_EXECUTION'}, 'parameter_count': 2026920}
    save(result / 'verification.json', verification)
    path = write_review(work, {'fixture': True})
    doc = path.read_text(); parser = Inspector(); parser.feed(doc)
    assert len(parser.ids) == len(set(parser.ids)) and not parser.sources
    assert 'Fit target not reached' in doc and 'EXPLICIT_TEST_FIXTURE_NO_TORCH' in doc
    assert '__DATA__' not in doc and '__STATUS__' not in doc
    source = re.search(r'<script>(.*?)</script>', doc, re.S).group(1)
    script = work / 'review.js'; script.write_text(source)
    checked = subprocess.run(['node', '--check', str(script)], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
    raw = source.split('const D=', 1)[1].split(';\nconst q=', 1)[0]
    payload = json.loads(raw)
    assert len(payload['rows']) == 20 and payload['goal'] is False
    assert all((result / r['image']).resolve().is_file() for r in payload['rows'])
    assert all(len(r['truth']) == len(r['prediction']) == 32 for r in payload['rows'])
    assert len(payload['names']) == 32 and len(payload['edges']) == 31
    assert all(a in payload['names'] and b in payload['names'] for a, b in payload['edges'])
    # The review refuses misassociated labels before publication.
    bad = work / 'bad'; bad.mkdir(); shutil.copytree(work / 'input', bad / 'input')
    (bad / 'results').mkdir()
    save(bad / 'results/verification.json', verification)
    predicted['rows'].reverse(); save(bad / 'results/predictions.json', predicted)
    try:
        write_review(bad, {'fixture': True})
    except ValueError:
        pass
    else:
        raise AssertionError('Misassociated predictions accepted')
    assert not (bad / 'results/index.html').exists()
    report = {'schema': 'dancemotion.step69.review_release_checks.v1',
              'status': 'REVIEW_STRUCTURE_AND_JAVASCRIPT_CHECKED',
              'review_source_sha256': hashlib.sha256((PACKAGE / 'dm69_review.py').read_bytes()).hexdigest(),
              'actual_original_image_references': 20, 'targets_per_image': 32,
              'synthetic_prediction_fixture': 'Original targets plus (3,4) pixels: exactly 5 px error.',
              'negative_fit_goal_displayed': True, 'misassociated_prediction_rejected': True,
              'external_script_dependencies': 0,
              'node_version': subprocess.check_output(['node', '--version'], text=True).strip(),
              'javascript_syntax_check': 'passed',
              'not_tested': ['browser screenshot/rendering', 'Torch model', 'optimization', 'CUDA'],
              'fixture_files_not_release_outputs': True}
    save(BASE / 'review_checks.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
