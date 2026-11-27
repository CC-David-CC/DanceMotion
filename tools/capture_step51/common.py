"""Create-only orchestration and source-publication utilities; no native imports."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
CHANGED = ('src/recorded_motion.py', 'tools/capture_step40/dependencies.json')
RECEIPT = 'data/step51_recording_installation.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strict_json(raw):
    def pairs(items):
        d = {}
        for k, v in items:
            require(k not in d, 'Duplicate JSON key: ' + k)
            d[k] = v
        return d
    def constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    def check(x):
        if type(x) is float:
            require(math.isfinite(x), 'Nonfinite JSON number')
        elif isinstance(x, dict):
            for v in x.values(): check(v)
        elif isinstance(x, list):
            for v in x: check(v)
    check(value)
    return value


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def safe_path(root, relative, *, file=False):
    require(isinstance(relative, str) and relative and '\\' not in relative,
            'Expected a relative path')
    q = Path(relative)
    require(not q.is_absolute() and '..' not in q.parts and q.parts, 'Path escapes project')
    root = Path(root).resolve(); p = root
    for part in q.parts:
        p /= part
        require(not p.is_symlink(), 'Symlink refused: ' + str(p))
    p.resolve().relative_to(root)
    if file: require(p.is_file(), 'Missing ordinary file: ' + str(p))
    return p


def publish(path, value):
    path = Path(path)
    require(not path.is_symlink(), 'Symlink publication refused')
    raw = value if isinstance(value, bytes) else encoded(value)
    with path.open('xb') as f: f.write(raw)


def package_manifest():
    manifest = strict_json((HERE/'SHA256SUMS.json').read_bytes())
    actual = {str(p.relative_to(HERE)) for p in HERE.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.name != 'SHA256SUMS.json'}
    require(set(manifest) == actual, 'Package file inventory changed')
    for rel, h in manifest.items():
        require(sha(safe_path(HERE, rel, file=True)) == h, 'Package file changed: ' + rel)
    return manifest


def checkpoint_inputs(root):
    cp = strict_json((HERE/'checkpoint.json').read_bytes())
    paths = {cp[k]: cp[h] for k,h in (('report','report_sha256'),
             ('canonical_file','canonical_sha256'),('model_file','model_sha256'),
             ('stage_source','stage_source_sha256'),
             ('previous_inspection_report','previous_inspection_report_sha256'))}
    for rel, h in paths.items():
        require(sha(safe_path(root, rel, file=True)) == h, 'Checkpoint changed: ' + rel)
    report = strict_json(safe_path(root, cp['report'], file=True).read_bytes())
    require(report.get('status') == 'MOVING_TARGET_EXPERIMENT_COMPLETE'
            and report.get('motion_status') == cp['accepted_motion_status']
            and report.get('outcome', {}).get('passed') is True, 'Accepted Step 50 report required')
    trials = [t for t in report.get('trials', []) if t.get('label') == cp['trial']]
    require(len(trials) == 1, 'Selected trial absent or duplicated')
    trial = trials[0]
    require(trial.get('completed') is True and trial.get('motion_verdict', {}).get('passed') is True
            and trial.get('canonical_samples') == cp['canonical_samples'], 'Incomplete or failed selected trial')
    require(cp['canonical_file'] == str(Path(cp['report']).parent/trial['canonical_file'])
            and cp['canonical_sha256'] == trial['canonical_sha256'], 'Canonical receipt binding changed')
    require(cp['model_file'] == str(Path(cp['report']).parent/report['model_file'])
            and cp['model_sha256'] == report['model_sha256'], 'Physics model binding changed')
    require(report['input_sha256'][cp['stage_source']] == cp['stage_source_sha256'], 'Stage receipt mismatch')
    return cp, paths


def recheck(root, hashes):
    for rel, h in hashes.items():
        require(sha(safe_path(root, rel, file=True)) == h, 'Input changed: ' + rel)
