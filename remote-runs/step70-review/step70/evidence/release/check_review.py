"""Display wiring checks only; this script does not train or create model results.

Both branch slots deliberately reuse actual Step69 predictions. The fixture's
verification status is constructed solely to exercise a completed-result UI.
Its HTML is marked DISPLAY FIXTURE and is not a Step70 experiment result.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

BASE = Path(__file__).resolve().parent
PACKAGE = BASE.parents[1] / 'step70_package'
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(PACKAGE / 'reference'))
import dm69_data
import dm70_learning
from dm70_review import write_review

FIXTURE = BASE / 'ui_fixture'
FIXTURE.mkdir()
(FIXTURE / 'reference').mkdir()
(FIXTURE / 'reference' / 'input').symlink_to(PACKAGE / 'reference/input', target_is_directory=True)
(FIXTURE / 'reference/results').mkdir()
(FIXTURE / 'results').mkdir()
source = dm69_data.read_json(PACKAGE / 'reference/results/predictions.json')
source_path = PACKAGE / 'reference/results/predictions.json'
(FIXTURE / 'reference/results/predictions.json').write_bytes(source_path.read_bytes())
for name in ('control', 'lower_lr'):
    folder = FIXTURE / 'results' / name
    folder.mkdir()
    value = copy.deepcopy(source)
    value['display_fixture_note'] = 'Actual Step69 predictions reused unchanged; no Step70 branch was trained.'
    (folder / 'predictions.json').write_text(json.dumps(value, indent=2) + '\n')

# Consume the production evaluation implementation with real source predictions.
# This call computes no model forward and performs no optimizer update.
data = dm69_data.validate(PACKAGE / 'reference/input')
data['targets_xy'] = np.asarray([r['pixel_xy'] for r in data['rows']], dtype=np.float64)
ctx = SimpleNamespace(data=data, reference=SimpleNamespace(data=dm69_data),
                      experiment={'fit_criteria': data['experiment']['fit_criteria']})
summary = dm70_learning.measurements(ctx, np.asarray([r['pixel_xy'] for r in source['rows']], dtype=np.float64))
assert summary['above_8px_count'] == 23
assert summary['fit_goal_met'] is False
fixture_verification = {
    'status': 'STEP70_PAIRED_CHECKPOINTS_VERIFIED',
    'display_fixture_only': True,
    'note': 'Constructed display metadata only; both branches reuse genuine Step69 predictions unchanged.',
    'baseline': summary,
    'branches': {'control': summary, 'lower_lr': summary},
}
(FIXTURE / 'results/verification.json').write_text(json.dumps(fixture_verification, indent=2) + '\n')
html = write_review(FIXTURE, {'display_fixture_only': True})
original_html = html.read_text()
script = re.search(r'<script>\s*(.*?)\s*</script>', original_html, re.S).group(1)
payload = json.loads(re.search(r"'use strict';const D=(.*?);\nconst q=", script, re.S).group(1))
assert len(payload['samples']) == 20
assert len(payload['states']) == 4 and len(payload['cameras']) == 5
assert payload['run_order'] == ['baseline', 'control', 'lower_lr']
assert payload['names'] == data['experiment']['joint_names']
assert payload['source_size'] == [1280, 720] and payload['input_size'] == [640, 360]
for i, sample in enumerate(payload['samples']):
    assert sample['truth'] == data['rows'][i]['pixel_xy']
    assert (html.parent / sample['image']).resolve().is_file()
    for name in payload['run_order']:
        assert sample['predictions'][name] == source['rows'][i]['pixel_xy']
        assert sample['metrics'][name] == summary['fit_metrics']['per_image'][i]
assert not re.search(r'<script\b[^>]*\bsrc=', original_html)
assert 'fetch(' not in script
checks = ['20 original image references resolve', 'all 1,920 prediction pairs retain actual source coordinates',
          'all authoritative per-image metrics preserved', 'five cameras by four states is complete',
          'standalone JavaScript has no external script or fetch dependency']
script_path = BASE / 'generated_review.js'
script_path.write_text(script)
subprocess.run(['node', '--check', str(script_path)], check=True, capture_output=True, text=True)
checks.append('embedded JavaScript syntax valid')
# Do not overwrite an existing review page.
try:
    write_review(FIXTURE, {})
    raise AssertionError('Existing review was overwritten')
except FileExistsError:
    assert html.read_text() == original_html
checks.append('existing output protected by create-only write')
# A prediction array for a different observation must not be attached to an RGB.
path = FIXTURE / 'results/control/predictions.json'
valid = path.read_text()
mutated = json.loads(valid)
mutated['rows'][0]['sample_id'] = 'fixture_deliberately_wrong_sample'
path.write_text(json.dumps(mutated))
try:
    write_review(FIXTURE, {})
    raise AssertionError('Wrong observation association was accepted')
except ValueError as exc:
    assert 'prediction association differs' in str(exc)
finally:
    path.write_text(valid)
checks.append('wrong prediction-to-image association rejected before output write')
# Label the on-disk UI fixture prominently if it is opened during inspection.
banner = '<aside style="background:#702b00;color:white;padding:16px;font:bold 18px system-ui">DISPLAY FIXTURE ONLY — both branch slots reuse actual Step69 predictions. No Step70 training occurred in this check.</aside>'
html.write_text(original_html.replace('<body>', '<body>' + banner, 1))
receipt = {
    'status': 'STEP70_REVIEW_DATA_AND_SYNTAX_CHECKED',
    'display_fixture_only': True,
    'optimizer_updates_performed': 0,
    'actual_source_predictions_sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(),
    'review_source_sha256': hashlib.sha256((PACKAGE / 'dm70_review.py').read_bytes()).hexdigest(),
    'checks': checks,
    'limitation': 'Constructed completion metadata exercises display wiring. This is not checkpoint verification or a new learning outcome.',
}
(BASE / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
